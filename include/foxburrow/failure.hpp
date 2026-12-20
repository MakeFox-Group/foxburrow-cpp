#pragma once

// Why a job's work failed, as a type (plan DESIGN 9.2 §1).
//
// A failure is classed where it is thrown or caught, by the exception's TYPE, never by reading its text: the
// throw site that knows the reason says it (JobFailure and the types derived from it), the arena's refusal is an
// ArenaOutOfMemory, and torch's and CUDA's own exceptions are classed by their type and error code. The one
// place a text is read is the foreign-library adapter in failure.cpp (cuBLAS's and cuDNN's status names inside a
// c10::Error, the CUDA driver's error string), by exact token, because those libraries say nothing else.
//
// Each reason has ONE row in kErrorReasons: its wire word, the coarse ErrorClass the bot has always been sent
// (wire_words.hpp), what it does to the card, and what the runner does with it. The message text the user and
// the logs see is unchanged by any of this.

#include "foxburrow/wire_words.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>

namespace foxburrow {

// Order = the wire order of the welcome's list; append only once shipped.
enum class ErrorReason : std::uint8_t {
    Unclassified,            // a plain std::runtime_error / std::exception with no reason: today's fall-through
    Invariant,               // std::logic_error family, or a plain c10::Error (a TORCH_CHECK): an engine defect
    RequestInvalid,          // the request's own values cannot be run
    ModelUnknown,            // a name this burrow has never seen
    ModelFileUnreadable,     // a ready model file the run could not open or read (model_file_unreadable.hpp)
    ModelUnusable,           // the file's content cannot be used (missing tensor, wrong layout)
    ModelFileChanged,        // a model file was replaced or cut short while it was read: retried (its path is
                             // put on the unreadable list, so the registry looks at its version again)
    OwnFileFailed,           // one of the burrow's own files (a training's state, checkpoint, export) could not be
                             // read or written: that work's fault, retried, never "a model this burrow lacks" nor
                             // a capacity bounce (own_file)
    LoraFamilyMismatch,      // a ready LoRA of another family
    BakeNonFinite,           // a LoRA bake overflowed the model dtype
    ConditioningNonFinite,   // NonFiniteConditioning
    OutputNonFinite,         // a stage produced non-finite values
    VideoEncoderRefused,     // NVENC refused the video's settings
    AcceptRefused,           // whole-DAG accept refusal ("accept: ..."): routing
    CardFull,                // the runner's ladder could not seat the stage
    HostFull,                // HostCapacityUnavailable, std::bad_alloc
    DiskWriteFailed,         // this burrow's disk refused a write (full, read-only, an I/O error): file_publish
    // A stage allocation the execution plan refused after reclaim: past its plan, held past the budget, no claim,
    // an abandoned card, or a span that could not be recorded (VmmSpace::last_refusal_cause says which).
    PlanOverdraft,
    StreamRingUnfunded,      // a committed streaming ring could not be materialised
    CardContextDead,         // poisoned / abandoned arena: the card is going offline
    CardUnavailable,         // the stage's device claim failed (card going offline or capturing)
    Torched,                 // a peer killed by the torch
    TooLargeHere,            // placement: no card of this burrow can seat it now
    WontFitForever,          // every allowed card structurally too small
    VideoTooLargeForEncoder, // the video's size is outside what the encoder takes
    OpDenied,                // a lane refuses an op it does not run
    ScheduleStall,           // reaped between stages, or never started
    RunStall,                // reaped: a RUNNING stage exceeded its deadline
    Displaced,               // an SDXL component displaced during its load
    DeviceOom,               // c10::OutOfMemoryError not from the arena, cudaErrorMemoryAllocation, a library's
                             // device allocation, NVENC out of memory: the evict-and-retry ladder's input
    ArenaRefusalCapacity,    // the arena refused for budget / driver shortfall / VA: a torch can help
    ArenaRefusalByteGate,    // the arena refused with the bytes in hand (any other refusal): no torch can help
    CudaTransient,           // cudaErrorUnknown (999): on this fleet a transient launch failure
    CudaStickyFault,         // the context is corrupt (700, 702, 710, 714-719, 53, 226): process recreation
    CudaContextInvalid,      // no or a destroyed context (201, 709): counts toward the card's recovery
    CudaJobFault,            // any other CUDA error from the job's work
    KernelUnavailable,       // the card cannot load an engine kernel or library (221, 301, 302, 500)
    HardwareFault,           // device lost / unavailable, ECC or NVLink uncorrectable, driver unusable
    LibraryInternal,         // cuBLAS / cuDNN internal error or execution failure
    LibraryDriverExec,       // CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER: quarantine until restart
    LibraryRefused,          // a library declined the call on this card (not supported here, busy, version): retried
    TrainPicturesMissing,    // a training dataset's pictures are not on this burrow
    SchedulerDown,           // the scheduler is not running
    Cancelled,               // the user's cancel (CancelledSignal)
};
inline constexpr std::size_t kErrorReasonCount = static_cast<std::size_t>(ErrorReason::Cancelled) + 1;

// What a failure of this reason does to the card it ran on (beyond the error count every runner failure adds).
enum class CardEffect : std::uint8_t {
    None,
    CountExecutionFailure,   // toward GpuRecovery's repeated-execution-failure offline
    OfflineSticky,           // poison + local offline + supervised process recreation
    OfflineHardware,         // announce offline + bounded probes
    Quarantine,              // the restart-required gate
};

// What the runner does with a failed stage of this reason.
enum class RunnerAction : std::uint8_t {
    FailNow,         // fail the members at once: no teardown, no in-place retry, no torch
    EvictAndRetry,   // the out-of-memory ladder
    Bounce,          // fail the members with the reason so the bot routes it elsewhere (no ladder)
    Cancel,          // the user's cancel
};

struct ErrorReasonRow {
    ErrorReason reason;
    std::string_view word;
    ErrorClass wire_class;
    CardEffect card;
    RunnerAction runner;
};

// wire_class is what the bot has been sent for the same failure until now (measured: plan DESIGN 9.2 E1), except
// the changes the design lists.
inline constexpr std::array<ErrorReasonRow, kErrorReasonCount> kErrorReasons = [] {
    using R = ErrorReason;
    using C = ErrorClass;
    using E = CardEffect;
    constexpr auto Count = CardEffect::CountExecutionFailure;   // (the table's one long name, so rows fit)
    using A = RunnerAction;
    return std::array<ErrorReasonRow, kErrorReasonCount>{{
        {R::Unclassified,            "unclassified",                C::Retryable, E::None, A::FailNow},
        {R::Invariant,               "invariant",                   C::Retryable, E::None, A::FailNow},
        {R::RequestInvalid,          "request_invalid",             C::ParamInvalid, E::None, A::FailNow},
        {R::ModelUnknown,            "model_unknown",               C::ModelNotFound, E::None, A::FailNow},
        {R::ModelFileUnreadable,     "model_file_unreadable",       C::ModelNotFound, E::None, A::FailNow},
        {R::ModelUnusable,           "model_unusable",              C::ModelNotFound, E::None, A::FailNow},
        {R::ModelFileChanged,        "model_file_changed",          C::Retryable, E::None, A::FailNow},
        {R::OwnFileFailed,           "own_file_failed",             C::Retryable, E::None, A::FailNow},
        {R::LoraFamilyMismatch,      "lora_family_mismatch",        C::ParamInvalid, E::None, A::FailNow},
        {R::BakeNonFinite,           "bake_non_finite",             C::ParamInvalid, E::None, A::FailNow},
        {R::ConditioningNonFinite,   "conditioning_non_finite",     C::Retryable, E::None, A::FailNow},
        {R::OutputNonFinite,         "output_non_finite",           C::Retryable, E::None, A::FailNow},
        {R::VideoEncoderRefused,     "video_encoder_refused",       C::ParamInvalid, E::None, A::FailNow},
        {R::AcceptRefused,           "accept_refused",              C::Capacity, E::None, A::Bounce},
        {R::CardFull,                "card_full",                   C::Capacity, E::None, A::Bounce},
        {R::HostFull,                "host_full",                   C::Capacity, E::None, A::Bounce},
        {R::DiskWriteFailed,         "disk_write_failed",           C::Capacity, E::None, A::Bounce},
        {R::PlanOverdraft,           "plan_overdraft",              C::Capacity, E::None, A::Bounce},
        {R::StreamRingUnfunded,      "stream_ring_unfunded",        C::Capacity, E::None, A::Bounce},
        {R::CardContextDead,         "card_context_dead",           C::Capacity, E::None, A::Bounce},
        {R::CardUnavailable,         "card_unavailable",            C::Capacity, E::None, A::Bounce},
        {R::Torched,                 "torched",                     C::OutOfMemoryHard, E::None, A::Bounce},
        {R::TooLargeHere,            "too_large_here",              C::OutOfMemoryHard, E::None, A::Bounce},
        {R::WontFitForever,          "wont_fit_forever",            C::WontFitForever, E::None, A::Bounce},
        {R::VideoTooLargeForEncoder, "video_too_large_for_encoder", C::WontFitForever, E::None, A::Bounce},
        {R::OpDenied,                "op_denied",                   C::Capacity, E::None, A::Bounce},
        {R::ScheduleStall,           "schedule_stall",              C::Capacity, E::None, A::Bounce},
        {R::RunStall,                "run_stall",                   C::Retryable, E::None, A::FailNow},
        {R::Displaced,               "displaced",                   C::Retryable, E::None, A::FailNow},
        {R::DeviceOom,               "device_oom",                  C::OutOfMemoryHard, E::None, A::EvictAndRetry},
        {R::ArenaRefusalCapacity,    "arena_refusal_capacity",      C::OutOfMemoryHard, E::None, A::EvictAndRetry},
        {R::ArenaRefusalByteGate,    "arena_refusal_byte_gate",     C::OutOfMemoryHard, E::None, A::EvictAndRetry},
        {R::CudaTransient,           "cuda_transient",              C::Capacity, Count, A::Bounce},
        {R::CudaStickyFault,         "cuda_sticky_fault",           C::ParamInvalid, E::OfflineSticky, A::FailNow},
        {R::CudaContextInvalid,      "cuda_context_invalid",        C::ParamInvalid, Count, A::FailNow},
        {R::CudaJobFault,            "cuda_job_fault",              C::ParamInvalid, E::None, A::FailNow},
        {R::KernelUnavailable,       "kernel_unavailable",          C::ModelNotFound, E::None, A::FailNow},
        {R::HardwareFault,           "hardware_fault",              C::GpuFault, E::OfflineHardware, A::FailNow},
        {R::LibraryInternal,         "library_internal",            C::Retryable, Count, A::FailNow},
        {R::LibraryDriverExec,       "library_driver_exec",         C::Capacity, E::Quarantine, A::Bounce},
        {R::LibraryRefused,          "library_refused",             C::Retryable, E::None, A::FailNow},
        {R::TrainPicturesMissing,    "train_pictures_missing",      C::Retryable, E::None, A::FailNow},
        {R::SchedulerDown,           "scheduler_down",              C::Retryable, E::None, A::FailNow},
        {R::Cancelled,               "cancelled",                   C::Cancelled, E::None, A::Cancel},
    }};
}();

// Each enumerator has exactly one row, at its own index.
consteval bool every_reason_once(const std::array<ErrorReasonRow, kErrorReasonCount>& rows) {
    for (std::size_t i = 0; i < rows.size(); ++i)
        if (static_cast<std::size_t>(rows[i].reason) != i) return false;
    return true;
}
static_assert(every_reason_once(kErrorReasons), "kErrorReasons: one row per ErrorReason, in enum order");

// (a value outside the enum, from a cast or a corrupted field, reads as unclassified, never out of bounds)
constexpr const ErrorReasonRow& error_reason_row(ErrorReason reason) {
    const auto index = static_cast<std::size_t>(reason);
    return kErrorReasons[index < kErrorReasons.size() ? index : 0];
}
constexpr std::string_view to_wire(ErrorReason reason) { return error_reason_row(reason).word; }
constexpr ErrorClass wire_class(ErrorReason reason) { return error_reason_row(reason).wire_class; }
constexpr CardEffect card_effect(ErrorReason reason) { return error_reason_row(reason).card; }
constexpr RunnerAction runner_action(ErrorReason reason) { return error_reason_row(reason).runner; }
// The card leaves rotation for it: a corrupt context (local, process recreation), a hardware fault (announced,
// probed) or a library quarantined until restart. The runner's offline gate, the module guard's event poison
// and the requeue's "never migrate inputs off this card" all ask this one question.
constexpr bool takes_card_offline(ErrorReason reason) {
    const auto effect = card_effect(reason);
    return effect == CardEffect::OfflineSticky || effect == CardEffect::OfflineHardware ||
           effect == CardEffect::Quarantine;
}
// The card, its CUDA context or a library on it reported the failure (a CUDA or library status, or the arena
// abandoning a dying context), out-of-memory aside: what a withdrawn job's failure must still be judged as
// (the next job must not inherit the card), what a card already offline turns into a dead-card bounce, and what
// the runner's memory forensics are printed for. A validation error, a refusal or an invariant is not.
bool device_failure(ErrorReason reason) noexcept;

// What travels from the catch to the bot.
struct Failure {
    ErrorReason reason = ErrorReason::Unclassified;
    std::string message;   // the text the user and the logs see: unchanged from today
};

// The same failure, its text said in a caller's words first ("decompose failed: " + the text): the reason stays.
inline Failure with_prefix(Failure failure, std::string_view prefix) {
    failure.message.insert(0, prefix);
    return failure;
}

// Thrown where the reason is known.
class JobFailure : public std::runtime_error {
public:
    JobFailure(ErrorReason reason, const std::string& message) : std::runtime_error(message), reason_(reason) {}
    ErrorReason reason() const noexcept { return reason_; }

private:
    ErrorReason reason_;
};

// A request whose own values cannot be run.
class RequestInvalid final : public JobFailure {
public:
    explicit RequestInvalid(const std::string& message) : JobFailure(ErrorReason::RequestInvalid, message) {}
};

// A status from a library the engine calls itself (cuBLAS and cuBLASLt share cublasStatus_t; NVENC's
// NVENCSTATUS). Its reason comes from the status (library_status_reason).
enum class Library : std::uint8_t { Cublas, Nvenc };
class LibraryFailure final : public JobFailure {
public:
    LibraryFailure(Library library, int status, const std::string& message);
    Library library() const noexcept { return library_; }
    int status() const noexcept { return status_; }

private:
    Library library_;
    int status_;
};
ErrorReason library_status_reason(Library library, int status) noexcept;

// THE classifier: by type, most derived first. A failure of no known type is Unclassified, and its first line
// is said once (WARN, up to 256 distinct heads) so the throw site is found and given a reason.
Failure classify_failure(std::exception_ptr error) noexcept;
// The same, from a caught reference.
Failure failure_of(const std::exception& error) noexcept;

// The reason of a CUDA runtime error code (every enumerator of the build's CUDA, listed by name: -Wswitch).
ErrorReason cuda_error_reason(int cuda_error) noexcept;

}  // namespace foxburrow
