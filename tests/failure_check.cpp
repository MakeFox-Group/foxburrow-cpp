// failure_check — the error model of plan DESIGN 9.2 §1 (include/foxburrow/failure.hpp, src/failure.cpp).
//
//   T1  the table: every reason's word is lower_snake and unique, and its wire class is the one the bot was
//       sent for the same failure until now (the design's "Today" column, measured in E1), but for the changes
//       the design lists.
//   T2  the classifier: one case per branch of failure_of / classify_failure, by type: a JobFailure, the arena's
//       refusal of each kind, torch's OOM, a CUDA error by code (the measured codes of E1), a library's status
//       inside a plain c10::Error (cuBLAS, cuDNN, the CUDA runtime's and driver's own strings), a TORCH_CHECK,
//       std::bad_alloc, std::logic_error, a plain runtime_error, and a thrown value that is no exception. A
//       JobFailure's text no longer matters ("cancel_style.safetensors: unknown lora" is model_unknown).
//   T4a only an out-of-memory reason takes the runner's evict-and-retry ladder.
//
// HOST-ONLY: no device is touched (the CUDA and driver error strings need no context). Under a second.

#include "foxburrow/arena_oom.hpp"
#include "foxburrow/failure.hpp"
#include "foxburrow/failure_throw.hpp"
#include "foxburrow/model_file_unreadable.hpp"
#include "foxburrow/vmm_driver.hpp"

#include <c10/cuda/CUDAException.h>
#include <c10/util/Exception.h>
#include <ATen/cuda/Exceptions.h>
#include <cuda_runtime_api.h>

#include "nvEncodeAPI.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using foxburrow::ErrorClass;
using foxburrow::ErrorReason;

int failures = 0;
int checks = 0;

void expect(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
}

std::string word(ErrorReason reason) { return std::string(foxburrow::to_wire(reason)); }

template <typename Throw>
void classed(const std::string& name, ErrorReason expected, Throw&& thrower) {
    try {
        thrower();
        expect(false, name + ": nothing was thrown");
    } catch (...) {
        const auto failure = foxburrow::classify_failure(std::current_exception());
        expect(failure.reason == expected, name + ": " + word(failure.reason) + ", expected " + word(expected));
    }
}

const c10::SourceLocation kHere{"failure_check", __FILE__, static_cast<std::uint32_t>(__LINE__)};

}  // namespace

int main() {
    // ── T1 ──
    std::set<std::string_view> words;
    for (const auto& row : foxburrow::kErrorReasons) {
        expect(words.insert(row.word).second, "T1: word " + std::string(row.word) + " is unique");
        bool snake = !row.word.empty();
        for (const char c : row.word) snake = snake && ((c >= 'a' && c <= 'z') || c == '_');
        expect(snake, "T1: word " + std::string(row.word) + " is lower_snake");
    }
    // The wire class of each reason, written out here from the design's table (not read from failure.hpp).
    const std::pair<ErrorReason, ErrorClass> today[] = {
        {ErrorReason::Unclassified, ErrorClass::Retryable},
        {ErrorReason::Invariant, ErrorClass::Retryable},   // (changed: was param_invalid when its text said so)
        {ErrorReason::RequestInvalid, ErrorClass::ParamInvalid},
        {ErrorReason::ModelUnknown, ErrorClass::ModelNotFound},
        {ErrorReason::ModelFileUnreadable, ErrorClass::ModelNotFound},
        {ErrorReason::ModelUnusable, ErrorClass::ModelNotFound},   // (changed: was by text)
        {ErrorReason::ModelFileChanged, ErrorClass::Retryable},   // (new: was an unclassified retry)
        {ErrorReason::OwnFileUnreadable, ErrorClass::Retryable},   // (new: was an unclassified retry)
        {ErrorReason::LoraFamilyMismatch, ErrorClass::ParamInvalid},
        {ErrorReason::BakeNonFinite, ErrorClass::ParamInvalid},
        {ErrorReason::ConditioningNonFinite, ErrorClass::Retryable},
        {ErrorReason::OutputNonFinite, ErrorClass::Retryable},
        {ErrorReason::VideoEncoderRefused, ErrorClass::ParamInvalid},
        {ErrorReason::AcceptRefused, ErrorClass::Capacity},
        {ErrorReason::CardFull, ErrorClass::Capacity},
        {ErrorReason::HostFull, ErrorClass::Capacity},   // (changed: bad_alloc was retryable)
        {ErrorReason::DiskWriteFailed, ErrorClass::Capacity},   // (new: a disk's refusal was unclassified)
        {ErrorReason::PlanOverdraft, ErrorClass::Capacity},
        {ErrorReason::StreamRingUnfunded, ErrorClass::Capacity},
        {ErrorReason::CardContextDead, ErrorClass::Capacity},
        {ErrorReason::CardUnavailable, ErrorClass::Capacity},
        {ErrorReason::Torched, ErrorClass::OutOfMemoryHard},
        {ErrorReason::TooLargeHere, ErrorClass::OutOfMemoryHard},
        {ErrorReason::WontFitForever, ErrorClass::WontFitForever},
        {ErrorReason::VideoTooLargeForEncoder, ErrorClass::WontFitForever},
        {ErrorReason::OpDenied, ErrorClass::Capacity},
        {ErrorReason::ScheduleStall, ErrorClass::Capacity},
        {ErrorReason::RunStall, ErrorClass::Retryable},
        {ErrorReason::Displaced, ErrorClass::Retryable},
        {ErrorReason::DeviceOom, ErrorClass::OutOfMemoryHard},
        {ErrorReason::ArenaRefusalCapacity, ErrorClass::OutOfMemoryHard},
        {ErrorReason::ArenaRefusalByteGate, ErrorClass::OutOfMemoryHard},
        {ErrorReason::CudaTransient, ErrorClass::Capacity},
        {ErrorReason::CudaStickyFault, ErrorClass::ParamInvalid},
        {ErrorReason::CudaContextInvalid, ErrorClass::ParamInvalid},
        {ErrorReason::CudaJobFault, ErrorClass::ParamInvalid},
        {ErrorReason::KernelUnavailable, ErrorClass::ModelNotFound},
        {ErrorReason::HardwareFault, ErrorClass::GpuFault},
        {ErrorReason::LibraryInternal, ErrorClass::Retryable},
        {ErrorReason::LibraryDriverExec, ErrorClass::Capacity},
        {ErrorReason::LibraryRefused, ErrorClass::Retryable},
        {ErrorReason::TrainPicturesMissing, ErrorClass::Retryable},
        {ErrorReason::SchedulerDown, ErrorClass::Retryable},
        {ErrorReason::Cancelled, ErrorClass::Cancelled},
    };
    expect(std::size(today) == foxburrow::kErrorReasonCount, "T1: the expected table names every reason");
    for (const auto& [reason, cls] : today)
        expect(foxburrow::wire_class(reason) == cls,
               "T1: " + word(reason) + " is " + std::string(foxburrow::to_wire(foxburrow::wire_class(reason))) +
                   ", expected " + std::string(foxburrow::to_wire(cls)));

    // ── T2 ──
    for (const auto& row : foxburrow::kErrorReasons)
        classed("JobFailure " + std::string(row.word), row.reason,
                [&] { throw foxburrow::JobFailure(row.reason, "any text"); });
    classed("a cancel-named LoRA", ErrorReason::ModelUnknown,
            [] { throw foxburrow::JobFailure(ErrorReason::ModelUnknown, "cancel_style.safetensors: unknown lora"); });
    classed("RequestInvalid", ErrorReason::RequestInvalid, [] { throw foxburrow::RequestInvalid("width must be"); });
    classed("ModelFileUnreadable", ErrorReason::ModelFileUnreadable,
            [] { throw foxburrow::ModelFileUnreadable(EACCES, "/m/x.safetensors", "open(/m/x.safetensors)"); });

    using R = fb::VmmSpace::Reason;
    classed("arena budget", ErrorReason::ArenaRefusalCapacity,
            [] { throw foxburrow::ArenaOutOfMemory(R::budget, kHere, "CUDA out of memory."); });
    classed("arena driver shortfall", ErrorReason::ArenaRefusalCapacity,
            [] { throw foxburrow::ArenaOutOfMemory(R::driver_shortfall, kHere, "CUDA out of memory."); });
    classed("arena VA", ErrorReason::ArenaRefusalCapacity,
            [] { throw foxburrow::ArenaOutOfMemory(R::va_exhausted, kHere, "CUDA out of memory."); });
    classed("arena map failed", ErrorReason::ArenaRefusalByteGate,
            [] { throw foxburrow::ArenaOutOfMemory(R::map_failed, kHere, "CUDA out of memory."); });
    classed("arena unknown rung", ErrorReason::ArenaRefusalByteGate,
            [] { throw foxburrow::ArenaOutOfMemory(R::none, kHere, "CUDA out of memory."); });
    classed("arena refusal caught as an OutOfMemoryError", ErrorReason::ArenaRefusalCapacity, [] {
        try {
            throw foxburrow::ArenaOutOfMemory(R::budget, kHere, "CUDA out of memory.");
        } catch (const c10::OutOfMemoryError&) {
            throw;   // (a torch caller's rethrow keeps the dynamic type)
        }
    });
    classed("torch OOM", ErrorReason::DeviceOom, [] { throw c10::OutOfMemoryError(kHere, "CUDA out of memory."); });

    const std::pair<int, ErrorReason> codes[] = {
        {2, ErrorReason::DeviceOom},
        {700, ErrorReason::CudaStickyFault},
        {710, ErrorReason::CudaStickyFault},
        {53, ErrorReason::CudaStickyFault},
        {226, ErrorReason::CudaStickyFault},
        {999, ErrorReason::CudaTransient},
        {46, ErrorReason::HardwareFault},
        {802, ErrorReason::HardwareFault},
        {35, ErrorReason::HardwareFault},
        {9, ErrorReason::CudaJobFault},
        {101, ErrorReason::CudaJobFault},
        {201, ErrorReason::CudaContextInvalid},
        {709, ErrorReason::CudaContextInvalid},
        {500, ErrorReason::KernelUnavailable},
        {123456, ErrorReason::CudaJobFault},   // (a number CUDA does not name)
    };
    for (const auto& [code, reason] : codes)
        classed("AcceleratorError " + std::to_string(code), reason,
                [code = code] { throw c10::AcceleratorError(kHere, code, "CUDA error"); });

    const std::pair<const char*, ErrorReason> texts[] = {
        {"CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`", ErrorReason::DeviceOom},
        {"CUDA error: CUBLAS_STATUS_NOT_INITIALIZED when calling `cublasCreate(handle)`", ErrorReason::DeviceOom},
        {"CUDA error: CUBLAS_STATUS_INTERNAL_ERROR when calling `cublasLtMatmul(...)`", ErrorReason::LibraryInternal},
        {"CUDA error: CUBLAS_STATUS_INVALID_VALUE when calling `cublasGemmEx(...)`", ErrorReason::CudaJobFault},
        {"CUDA error: an illegal memory access was encountered", ErrorReason::CudaStickyFault},
        {"CUDA error: unspecified launch failure in prior launch", ErrorReason::CudaStickyFault},
        {"CUDA error: invalid device context", ErrorReason::CudaContextInvalid},
        {"CUDA error: unknown error", ErrorReason::CudaTransient},
        {"CUDA error: no CUDA-capable device is detected", ErrorReason::HardwareFault},
        {"CUDA error: invalid configuration argument", ErrorReason::CudaJobFault},
        {"CUDA error: words no library says", ErrorReason::CudaJobFault},
        {"CUDA driver error: device-side assert triggered", ErrorReason::CudaStickyFault},
        {"CUDA driver error: out of memory", ErrorReason::DeviceOom},
        {"CUDA driver error: invalid argument", ErrorReason::CudaJobFault},
        {"the engine's own TORCH_CHECK", ErrorReason::Invariant},
    };
    for (const auto& [text, reason] : texts)
        classed(std::string("c10::Error \"") + text + "\"", reason, [text = text] { throw c10::Error(kHere, text); });
    const std::pair<const char*, ErrorReason> cudnn[] = {
        {"cuDNN error: CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER", ErrorReason::LibraryDriverExec},
        {"cuDNN error: CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED", ErrorReason::DeviceOom},
        {"cuDNN error: CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED", ErrorReason::HostFull},
        {"cuDNN error: CUDNN_STATUS_EXECUTION_FAILED", ErrorReason::LibraryInternal},
        {"cuDNN error: CUDNN_STATUS_NOT_SUPPORTED_SHAPE", ErrorReason::LibraryRefused},
        {"cuDNN Frontend error: [cudnn_frontend] Error: CUDNN_STATUS_ALLOC_FAILED in build", ErrorReason::DeviceOom},
        {"cuDNN Frontend error: [cudnn_frontend] Error: No execution plans support the graph.",
         ErrorReason::LibraryRefused},
        {"cuDNN error: CUDNN_STATUS_BAD_PARAM", ErrorReason::Invariant},
        {"cuDNN Frontend error: no engine", ErrorReason::LibraryRefused},   // (the frontend declining the graph)
    };
    for (const auto& [text, reason] : cudnn)
        classed(std::string("CuDNNError \"") + text + "\"", reason,
                [text = text] { throw c10::CuDNNError(kHere, text); });
    // Every string the runtime and the driver name classifies as its own code does (the adapter's tables are
    // scanned, not listed: one code the scan or the match misses is a sticky or hardware fault read as a job's).
    {
        const std::string unnamed = cudaGetErrorString(static_cast<cudaError_t>(0x7fffffff));
        int runtime_named = 0, driver_named = 0;
        for (int code = 1; code < 2000; ++code) {
            const std::string text = cudaGetErrorString(static_cast<cudaError_t>(code));
            if (text != unnamed) {
                ++runtime_named;
                const auto got = foxburrow::failure_of(c10::Error(kHere, "CUDA error: " + text)).reason;
                // ("device kernel image is invalid" is both 200 and 300; each is a job fault)
                expect(got == foxburrow::cuda_error_reason(code),
                       "T2: runtime " + std::to_string(code) + " \"" + text + "\" is " + word(got));
            }
            const std::string driver = fb::vmm::error_string(static_cast<CUresult>(code));
            if (!driver.starts_with("CUresult ")) {
                ++driver_named;
                const auto got = foxburrow::failure_of(c10::Error(kHere, "CUDA driver error: " + driver)).reason;
                expect(got == foxburrow::cuda_error_reason(code),
                       "T2: driver " + std::to_string(code) + " \"" + driver + "\" is " + word(got));
            }
        }
        expect(runtime_named >= 130, "T2: the runtime names " + std::to_string(runtime_named) + " codes");
        expect(driver_named >= 100, "T2: the driver names " + std::to_string(driver_named) + " codes");
    }
    // The longest string at a word's end: "unspecified launch failure" (719) and the same text at a boundary; a
    // text that only begins with a CUDA string, mid-word, is none of them.
    const std::pair<const char*, ErrorReason> bounds[] = {
        {"CUDA error: unspecified launch failure", ErrorReason::CudaStickyFault},
        {"CUDA error: unspecified launch failure\nCUDA kernel errors might be", ErrorReason::CudaStickyFault},
        {"CUDA error: out of memory (while allocating)", ErrorReason::DeviceOom},
        {"CUDA error: out of memory.", ErrorReason::DeviceOom},
        {"CUDA error: out of memoryless", ErrorReason::CudaJobFault},
    };
    for (const auto& [text, reason] : bounds)
        classed(std::string("boundary \"") + text + "\"", reason, [text = text] { throw c10::Error(kHere, text); });
    classed("TORCH_CHECK", ErrorReason::Invariant, [] { TORCH_CHECK(false, "x"); });
    classed("bad_alloc", ErrorReason::HostFull, [] { throw std::bad_alloc(); });
    classed("invalid_argument", ErrorReason::Invariant, [] { throw std::invalid_argument("x"); });
    classed("runtime_error", ErrorReason::Unclassified, [] { throw std::runtime_error("x"); });
    classed("an int", ErrorReason::Unclassified, [] { throw 42; });
    expect(foxburrow::classify_failure(nullptr).reason == ErrorReason::Unclassified,
           "T2: no exception is unclassified");
    {
        const foxburrow::LibraryFailure nvenc(foxburrow::Library::Nvenc, NV_ENC_ERR_OUT_OF_MEMORY, "out of memory");
        expect(nvenc.reason() == ErrorReason::DeviceOom, "T2: NV_ENC_ERR_OUT_OF_MEMORY is device_oom");
        const foxburrow::LibraryFailure busy(foxburrow::Library::Nvenc, NV_ENC_ERR_ENCODER_BUSY, "busy");
        expect(busy.reason() == ErrorReason::LibraryRefused, "T2: NV_ENC_ERR_ENCODER_BUSY is library_refused");
    }
    {
        const auto failure = foxburrow::failure_of(std::runtime_error("the text\nsecond line"));
        expect(failure.message == "the text\nsecond line", "T2: the message is the exception's whole text");
    }

    // ── T4a ──
    for (const auto& row : foxburrow::kErrorReasons) {
        const bool oom = row.reason == ErrorReason::DeviceOom || row.reason == ErrorReason::ArenaRefusalCapacity ||
                         row.reason == ErrorReason::ArenaRefusalByteGate;
        expect((foxburrow::runner_action(row.reason) == foxburrow::RunnerAction::EvictAndRetry) == oom,
               "T4a: " + std::string(row.word) + (oom ? " takes" : " does not take") + " the ladder");
    }

    // ── T2b: the throw helpers (failure_throw.hpp) ──
    // FB_CHECK_REASON: the reason by type, the text as TORCH_CHECK builds it.
    try {
        FB_CHECK_REASON(1 + 1 == 3, ErrorReason::LibraryRefused, "no algorithm for ", 7, " columns");
        expect(false, "T2b: FB_CHECK_REASON threw nothing");
    } catch (const foxburrow::JobFailure& failure) {
        expect(failure.reason() == ErrorReason::LibraryRefused, "T2b: FB_CHECK_REASON carries its reason");
        expect(std::string(failure.what()) == "no algorithm for 7 columns", "T2b: FB_CHECK_REASON's text");
    }
    bool passed = true;
    FB_CHECK_REASON(passed, ErrorReason::Invariant, "a check that holds throws nothing");
    expect(passed, "T2b: a holding FB_CHECK_REASON");
    // throw_cuda_error: the code decides, whatever words surround it; the text is "<what>: <the runtime's words>".
    classed("T2b: throw_cuda_error(illegal address)", ErrorReason::CudaStickyFault,
            [] { foxburrow::throw_cuda_error(cudaErrorIllegalAddress, "pinned_staging: copy"); });
    classed("T2b: throw_cuda_error(out of memory) in words that say invalid", ErrorReason::DeviceOom,
            [] { foxburrow::throw_cuda_error(cudaErrorMemoryAllocation, "invalid geometry"); });
    bool thrown = false;
    try {
        foxburrow::throw_cuda_error(cudaErrorIllegalAddress, "fp8 GEMM x");
    } catch (const c10::AcceleratorError& error) {
        thrown = true;
        expect(error.get_error_code() == cudaErrorIllegalAddress, "T2b: throw_cuda_error keeps the code");
        // (the text that travels is failure_of's: the message alone, without torch's "Exception raised from"
        // and its frames, which what() carries)
        expect(foxburrow::failure_of(error).message
                   == std::string("fp8 GEMM x: ") + cudaGetErrorString(cudaErrorIllegalAddress),
               "T2b: throw_cuda_error's text, without a backtrace");
    }
    expect(thrown, "T2b: throw_cuda_error throws");
    // A JobFailure subclass keeps its reason through with_prefix.
    classed("T2b: RequestInvalid", ErrorReason::RequestInvalid, [] { throw foxburrow::RequestInvalid("bad"); });
    const auto prefixed = foxburrow::with_prefix(foxburrow::failure_of(foxburrow::RequestInvalid("x")), "decompose: ");
    expect(prefixed.reason == ErrorReason::RequestInvalid && prefixed.message == "decompose: x",
           "T2b: with_prefix keeps a JobFailure subclass's reason");

    std::printf("failure_check: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
