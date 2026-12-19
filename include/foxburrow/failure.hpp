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
    ModelAbsent,             // known, but a file the job needs is not here or not readable now
    ModelUnusable,           // the file's content cannot be used (missing tensor, wrong layout)
    LoraFamilyMismatch,      // a ready LoRA of another family
    BakeNonFinite,           // a LoRA bake overflowed the model dtype
    ConditioningNonFinite,   // NonFiniteConditioning
    OutputNonFinite,         // a stage produced non-finite values
    VideoEncoderRefused,     // NVENC refused the video's settings
    AcceptRefused,           // whole-DAG accept refusal ("accept: ..."): routing
    CardFull,                // the runner's ladder could not seat the stage
    HostFull,                // HostCapacityUnavailable, std::bad_alloc
    PlanOverdraft,           // a stage outgrew its committed resource plan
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
inline constexpr std::array<ErrorReasonRow, kErrorReasonCount> kErrorReasons{{
    {ErrorReason::Unclassified,            "unclassified",               ErrorClass::Retryable,      CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::Invariant,               "invariant",                  ErrorClass::Retryable,      CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::RequestInvalid,          "request_invalid",            ErrorClass::ParamInvalid,   CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::ModelUnknown,            "model_unknown",              ErrorClass::ModelNotFound,  CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::ModelAbsent,             "model_absent",               ErrorClass::ModelNotFound,  CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::ModelUnusable,           "model_unusable",             ErrorClass::ModelNotFound,  CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::LoraFamilyMismatch,      "lora_family_mismatch",       ErrorClass::ParamInvalid,   CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::BakeNonFinite,           "bake_non_finite",            ErrorClass::ParamInvalid,   CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::ConditioningNonFinite,   "conditioning_non_finite",    ErrorClass::Retryable,      CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::OutputNonFinite,         "output_non_finite",          ErrorClass::Retryable,      CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::VideoEncoderRefused,     "video_encoder_refused",      ErrorClass::ParamInvalid,   CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::AcceptRefused,           "accept_refused",             ErrorClass::Capacity,       CardEffect::None,                  RunnerAction::Bounce},
    {ErrorReason::CardFull,                "card_full",                  ErrorClass::Capacity,       CardEffect::None,                  RunnerAction::Bounce},
    {ErrorReason::HostFull,                "host_full",                  ErrorClass::Capacity,       CardEffect::None,                  RunnerAction::Bounce},
    {ErrorReason::PlanOverdraft,           "plan_overdraft",             ErrorClass::Capacity,       CardEffect::None,                  RunnerAction::Bounce},
    {ErrorReason::StreamRingUnfunded,      "stream_ring_unfunded",       ErrorClass::Capacity,       CardEffect::None,                  RunnerAction::Bounce},
    {ErrorReason::CardContextDead,         "card_context_dead",          ErrorClass::Capacity,       CardEffect::None,                  RunnerAction::Bounce},
    {ErrorReason::CardUnavailable,         "card_unavailable",           ErrorClass::Capacity,       CardEffect::None,                  RunnerAction::Bounce},
    {ErrorReason::Torched,                 "torched",                    ErrorClass::OutOfMemoryHard, CardEffect::None,                 RunnerAction::Bounce},
    {ErrorReason::TooLargeHere,            "too_large_here",             ErrorClass::OutOfMemoryHard, CardEffect::None,                 RunnerAction::Bounce},
    {ErrorReason::WontFitForever,          "wont_fit_forever",           ErrorClass::WontFitForever, CardEffect::None,                  RunnerAction::Bounce},
    {ErrorReason::VideoTooLargeForEncoder, "video_too_large_for_encoder", ErrorClass::WontFitForever, CardEffect::None,                 RunnerAction::Bounce},
    {ErrorReason::OpDenied,                "op_denied",                  ErrorClass::Capacity,       CardEffect::None,                  RunnerAction::Bounce},
    {ErrorReason::ScheduleStall,           "schedule_stall",             ErrorClass::Capacity,       CardEffect::None,                  RunnerAction::Bounce},
    {ErrorReason::RunStall,                "run_stall",                  ErrorClass::Retryable,      CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::Displaced,               "displaced",                  ErrorClass::Retryable,      CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::DeviceOom,               "device_oom",                 ErrorClass::OutOfMemoryHard, CardEffect::None,                 RunnerAction::EvictAndRetry},
    {ErrorReason::ArenaRefusalCapacity,    "arena_refusal_capacity",     ErrorClass::OutOfMemoryHard, CardEffect::None,                 RunnerAction::EvictAndRetry},
    {ErrorReason::ArenaRefusalByteGate,    "arena_refusal_byte_gate",    ErrorClass::OutOfMemoryHard, CardEffect::None,                 RunnerAction::EvictAndRetry},
    {ErrorReason::CudaTransient,           "cuda_transient",             ErrorClass::Capacity,       CardEffect::CountExecutionFailure, RunnerAction::Bounce},
    {ErrorReason::CudaStickyFault,         "cuda_sticky_fault",          ErrorClass::ParamInvalid,   CardEffect::OfflineSticky,         RunnerAction::FailNow},
    {ErrorReason::CudaContextInvalid,      "cuda_context_invalid",       ErrorClass::ParamInvalid,   CardEffect::CountExecutionFailure, RunnerAction::FailNow},
    {ErrorReason::CudaJobFault,            "cuda_job_fault",             ErrorClass::ParamInvalid,   CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::KernelUnavailable,       "kernel_unavailable",         ErrorClass::ModelNotFound,  CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::HardwareFault,           "hardware_fault",             ErrorClass::GpuFault,       CardEffect::OfflineHardware,       RunnerAction::FailNow},
    {ErrorReason::LibraryInternal,         "library_internal",           ErrorClass::Retryable,      CardEffect::CountExecutionFailure, RunnerAction::FailNow},
    {ErrorReason::LibraryDriverExec,       "library_driver_exec",        ErrorClass::Capacity,       CardEffect::Quarantine,            RunnerAction::Bounce},
    {ErrorReason::LibraryRefused,          "library_refused",            ErrorClass::Retryable,      CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::TrainPicturesMissing,    "train_pictures_missing",     ErrorClass::Retryable,      CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::SchedulerDown,           "scheduler_down",             ErrorClass::Retryable,      CardEffect::None,                  RunnerAction::FailNow},
    {ErrorReason::Cancelled,               "cancelled",                  ErrorClass::Cancelled,      CardEffect::None,                  RunnerAction::Cancel},
}};

// Each enumerator has exactly one row, at its own index.
consteval bool every_reason_once(const std::array<ErrorReasonRow, kErrorReasonCount>& rows) {
    for (std::size_t i = 0; i < rows.size(); ++i)
        if (static_cast<std::size_t>(rows[i].reason) != i) return false;
    return true;
}
static_assert(every_reason_once(kErrorReasons), "kErrorReasons: one row per ErrorReason, in enum order");

constexpr const ErrorReasonRow& error_reason_row(ErrorReason reason) {
    return kErrorReasons[static_cast<std::size_t>(reason)];
}
constexpr std::string_view to_wire(ErrorReason reason) { return error_reason_row(reason).word; }
constexpr ErrorClass wire_class(ErrorReason reason) { return error_reason_row(reason).wire_class; }
constexpr CardEffect card_effect(ErrorReason reason) { return error_reason_row(reason).card; }
constexpr RunnerAction runner_action(ErrorReason reason) { return error_reason_row(reason).runner; }

// What travels from the catch to the bot.
struct Failure {
    ErrorReason reason = ErrorReason::Unclassified;
    std::string message;   // the text the user and the logs see: unchanged from today
};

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
