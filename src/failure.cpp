#include "foxburrow/failure.hpp"

#include "foxburrow/arena_oom.hpp"
#include "foxburrow/vmm_driver.hpp"   // fb::vmm::error_string: the driver's own text for a CUresult

#include <c10/cuda/CUDAException.h>
#include <c10/util/Exception.h>
#include <cublas_api.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <spdlog/spdlog.h>

#include "nvEncodeAPI.h"

#include <algorithm>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace foxburrow {
namespace {

// A CUDA driver error's reason: the same as its runtime twin's (the two enums share every number they both have,
// with the same meaning: measured, plan DESIGN 9.2 E1). Every enumerator of the build's cuda.h, by name.
ErrorReason cu_result_reason(CUresult error) noexcept {
    switch (error) {
        case CUDA_SUCCESS:
            return ErrorReason::Invariant;
        case CUDA_ERROR_OUT_OF_MEMORY:
            return ErrorReason::DeviceOom;
        case CUDA_ERROR_UNKNOWN:
            return ErrorReason::CudaTransient;
        case CUDA_ERROR_CONTAINED: case CUDA_ERROR_ILLEGAL_ADDRESS: case CUDA_ERROR_LAUNCH_TIMEOUT:
        case CUDA_ERROR_ASSERT: case CUDA_ERROR_HARDWARE_STACK_ERROR: case CUDA_ERROR_ILLEGAL_INSTRUCTION:
        case CUDA_ERROR_MISALIGNED_ADDRESS: case CUDA_ERROR_INVALID_ADDRESS_SPACE: case CUDA_ERROR_INVALID_PC:
        case CUDA_ERROR_LAUNCH_FAILED:
            return ErrorReason::CudaStickyFault;
        case CUDA_ERROR_DEINITIALIZED: case CUDA_ERROR_STUB_LIBRARY: case CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER:
        case CUDA_ERROR_DEVICE_UNAVAILABLE: case CUDA_ERROR_NO_DEVICE: case CUDA_ERROR_ECC_UNCORRECTABLE:
        case CUDA_ERROR_NVLINK_UNCORRECTABLE: case CUDA_ERROR_SYSTEM_NOT_READY:
        case CUDA_ERROR_SYSTEM_DRIVER_MISMATCH:
            return ErrorReason::HardwareFault;
        case CUDA_ERROR_INVALID_CONTEXT: case CUDA_ERROR_CONTEXT_IS_DESTROYED:
            return ErrorReason::CudaContextInvalid;
        case CUDA_ERROR_JIT_COMPILER_NOT_FOUND: case CUDA_ERROR_FILE_NOT_FOUND:
        case CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND: case CUDA_ERROR_NOT_FOUND:
            return ErrorReason::KernelUnavailable;
        case CUDA_ERROR_INVALID_VALUE: case CUDA_ERROR_NOT_INITIALIZED: case CUDA_ERROR_PROFILER_DISABLED:
        case CUDA_ERROR_PROFILER_NOT_INITIALIZED: case CUDA_ERROR_PROFILER_ALREADY_STARTED:
        case CUDA_ERROR_PROFILER_ALREADY_STOPPED: case CUDA_ERROR_INVALID_DEVICE:
        case CUDA_ERROR_DEVICE_NOT_LICENSED: case CUDA_ERROR_INVALID_IMAGE: case CUDA_ERROR_CONTEXT_ALREADY_CURRENT:
        case CUDA_ERROR_MAP_FAILED: case CUDA_ERROR_UNMAP_FAILED: case CUDA_ERROR_ARRAY_IS_MAPPED:
        case CUDA_ERROR_ALREADY_MAPPED: case CUDA_ERROR_NO_BINARY_FOR_GPU: case CUDA_ERROR_ALREADY_ACQUIRED:
        case CUDA_ERROR_NOT_MAPPED: case CUDA_ERROR_NOT_MAPPED_AS_ARRAY: case CUDA_ERROR_NOT_MAPPED_AS_POINTER:
        case CUDA_ERROR_UNSUPPORTED_LIMIT: case CUDA_ERROR_CONTEXT_ALREADY_IN_USE:
        case CUDA_ERROR_PEER_ACCESS_UNSUPPORTED: case CUDA_ERROR_INVALID_PTX:
        case CUDA_ERROR_INVALID_GRAPHICS_CONTEXT: case CUDA_ERROR_UNSUPPORTED_PTX_VERSION:
        case CUDA_ERROR_JIT_COMPILATION_DISABLED: case CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY:
        case CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC: case CUDA_ERROR_INVALID_SOURCE:
        case CUDA_ERROR_SHARED_OBJECT_INIT_FAILED: case CUDA_ERROR_OPERATING_SYSTEM: case CUDA_ERROR_INVALID_HANDLE:
        case CUDA_ERROR_ILLEGAL_STATE: case CUDA_ERROR_LOSSY_QUERY: case CUDA_ERROR_NOT_READY:
        case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: case CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING:
        case CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: case CUDA_ERROR_PEER_ACCESS_NOT_ENABLED:
        case CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE: case CUDA_ERROR_TOO_MANY_PEERS:
        case CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED: case CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED:
        case CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE: case CUDA_ERROR_TENSOR_MEMORY_LEAK:
        case CUDA_ERROR_NOT_PERMITTED: case CUDA_ERROR_NOT_SUPPORTED: case CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE:
        case CUDA_ERROR_MPS_CONNECTION_FAILED: case CUDA_ERROR_MPS_RPC_FAILURE: case CUDA_ERROR_MPS_SERVER_NOT_READY:
        case CUDA_ERROR_MPS_MAX_CLIENTS_REACHED: case CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED:
        case CUDA_ERROR_MPS_CLIENT_TERMINATED: case CUDA_ERROR_CDP_NOT_SUPPORTED:
        case CUDA_ERROR_CDP_VERSION_MISMATCH: case CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED:
        case CUDA_ERROR_STREAM_CAPTURE_INVALIDATED: case CUDA_ERROR_STREAM_CAPTURE_MERGE:
        case CUDA_ERROR_STREAM_CAPTURE_UNMATCHED: case CUDA_ERROR_STREAM_CAPTURE_UNJOINED:
        case CUDA_ERROR_STREAM_CAPTURE_ISOLATION: case CUDA_ERROR_STREAM_CAPTURE_IMPLICIT:
        case CUDA_ERROR_CAPTURED_EVENT: case CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD: case CUDA_ERROR_TIMEOUT:
        case CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE: case CUDA_ERROR_EXTERNAL_DEVICE:
        case CUDA_ERROR_INVALID_CLUSTER_SIZE: case CUDA_ERROR_FUNCTION_NOT_LOADED:
        case CUDA_ERROR_INVALID_RESOURCE_TYPE: case CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION:
        case CUDA_ERROR_KEY_ROTATION: case CUDA_ERROR_STREAM_DETACHED: case CUDA_ERROR_GRAPH_RECAPTURE_FAILURE:
            return ErrorReason::CudaJobFault;
    }
    return ErrorReason::CudaJobFault;   // (a number this cuda.h does not name)
}

ErrorReason cublas_status_reason(cublasStatus_t status) noexcept {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS:
            return ErrorReason::Invariant;   // (a failure carrying success is the engine's own defect)
        // cublasCreate's failure: the handle's and workspace's allocations (the prod cublasCreate flood was
        // VRAM pressure, and the evict-and-retry ladder clears it)
        case CUBLAS_STATUS_NOT_INITIALIZED:
        case CUBLAS_STATUS_ALLOC_FAILED:
            return ErrorReason::DeviceOom;
        case CUBLAS_STATUS_EXECUTION_FAILED:
        case CUBLAS_STATUS_INTERNAL_ERROR:
            return ErrorReason::LibraryInternal;
        case CUBLAS_STATUS_INVALID_VALUE:
        case CUBLAS_STATUS_ARCH_MISMATCH:
        case CUBLAS_STATUS_MAPPING_ERROR:
        case CUBLAS_STATUS_NOT_SUPPORTED:
        case CUBLAS_STATUS_LICENSE_ERROR:
            return ErrorReason::CudaJobFault;
    }
    return ErrorReason::CudaJobFault;
}

ErrorReason nvenc_status_reason(NVENCSTATUS status) noexcept {
    switch (status) {
        case NV_ENC_SUCCESS:
            return ErrorReason::Invariant;
        // Sessions and surfaces allocate driver-side, outside the arena: the ladder's hard evict and emptyCache
        // return exactly the memory NVENC draws from.
        case NV_ENC_ERR_OUT_OF_MEMORY:
            return ErrorReason::DeviceOom;
        // (a user's video NVENC refuses is VideoEncoderRefused, thrown by the encoder with the video named; a
        // status alone, as before, is retried: UNSUPPORTED_PARAM and UNIMPLEMENTED say what one card's NVENC
        // generation lacks, and another card may have it)
        case NV_ENC_ERR_NO_ENCODE_DEVICE: case NV_ENC_ERR_UNSUPPORTED_DEVICE: case NV_ENC_ERR_INVALID_ENCODERDEVICE:
        case NV_ENC_ERR_INVALID_DEVICE: case NV_ENC_ERR_DEVICE_NOT_EXIST: case NV_ENC_ERR_INVALID_PTR:
        case NV_ENC_ERR_INVALID_EVENT: case NV_ENC_ERR_INVALID_PARAM: case NV_ENC_ERR_INVALID_CALL:
        case NV_ENC_ERR_ENCODER_NOT_INITIALIZED: case NV_ENC_ERR_UNSUPPORTED_PARAM: case NV_ENC_ERR_LOCK_BUSY:
        case NV_ENC_ERR_NOT_ENOUGH_BUFFER: case NV_ENC_ERR_INVALID_VERSION: case NV_ENC_ERR_MAP_FAILED:
        case NV_ENC_ERR_NEED_MORE_INPUT: case NV_ENC_ERR_ENCODER_BUSY: case NV_ENC_ERR_EVENT_NOT_REGISTERD:
        case NV_ENC_ERR_GENERIC: case NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY: case NV_ENC_ERR_UNIMPLEMENTED:
        case NV_ENC_ERR_RESOURCE_REGISTER_FAILED: case NV_ENC_ERR_RESOURCE_NOT_REGISTERED:
        case NV_ENC_ERR_RESOURCE_NOT_MAPPED: case NV_ENC_ERR_NEED_MORE_OUTPUT:
            return ErrorReason::LibraryRefused;
    }
    return ErrorReason::LibraryRefused;
}

// ── The foreign-text adapter ────────────────────────────────────────────────────────────────────────────────
// The ONE place a failure's text is read: what torch puts in a plain c10::Error for a library it called, by
// the library's own words, matched exactly.

// cuBLAS's status names, as at::cuda::blas::_cublasGetErrorEnum spells them.
struct CublasName {
    std::string_view name;
    cublasStatus_t status;
};
constexpr CublasName kCublasNames[] = {
    {"CUBLAS_STATUS_SUCCESS", CUBLAS_STATUS_SUCCESS},
    {"CUBLAS_STATUS_NOT_INITIALIZED", CUBLAS_STATUS_NOT_INITIALIZED},
    {"CUBLAS_STATUS_ALLOC_FAILED", CUBLAS_STATUS_ALLOC_FAILED},
    {"CUBLAS_STATUS_INVALID_VALUE", CUBLAS_STATUS_INVALID_VALUE},
    {"CUBLAS_STATUS_ARCH_MISMATCH", CUBLAS_STATUS_ARCH_MISMATCH},
    {"CUBLAS_STATUS_MAPPING_ERROR", CUBLAS_STATUS_MAPPING_ERROR},
    {"CUBLAS_STATUS_EXECUTION_FAILED", CUBLAS_STATUS_EXECUTION_FAILED},
    {"CUBLAS_STATUS_INTERNAL_ERROR", CUBLAS_STATUS_INTERNAL_ERROR},
    {"CUBLAS_STATUS_NOT_SUPPORTED", CUBLAS_STATUS_NOT_SUPPORTED},
    {"CUBLAS_STATUS_LICENSE_ERROR", CUBLAS_STATUS_LICENSE_ERROR},
};

// cuDNN's status names, as cudnnGetErrorString spells them (cuDNN 9.25's cudnn_graph.h; the engine never
// includes cuDNN, only libtorch calls it), plus the three 8.x names 9 keeps as aliases.
struct CudnnName {
    std::string_view name;
    ErrorReason reason;
};
constexpr CudnnName kCudnnNames[] = {
    {"CUDNN_STATUS_SUCCESS", ErrorReason::Invariant},
    {"CUDNN_STATUS_NOT_INITIALIZED", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_DEPRECATED", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_LICENSE_ERROR", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_RUNTIME_IN_PROGRESS", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_RUNTIME_FP_OVERFLOW", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED", ErrorReason::LibraryRefused},
    // (a parameter libtorch passed that cuDNN calls bad: the engine's or torch's defect)
    {"CUDNN_STATUS_BAD_PARAM", ErrorReason::Invariant},
    {"CUDNN_STATUS_BAD_PARAM_NULL_POINTER", ErrorReason::Invariant},
    {"CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER", ErrorReason::Invariant},
    {"CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED", ErrorReason::Invariant},
    {"CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND", ErrorReason::Invariant},
    {"CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT", ErrorReason::Invariant},
    {"CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH", ErrorReason::Invariant},
    {"CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH", ErrorReason::Invariant},
    {"CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES", ErrorReason::Invariant},
    {"CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE", ErrorReason::Invariant},
    {"CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH", ErrorReason::Invariant},
    {"CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE", ErrorReason::Invariant},
    {"CUDNN_STATUS_NOT_SUPPORTED", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_SHAPE", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_LAYOUT", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDA_DRIVER", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDART", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_SHARED_MEMORY_INSUFFICIENT", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_PADDING", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_BAD_LAUNCH_PARAM", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_CUDA_GRAPH_NATIVE_API", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_INTERNAL_ERROR", ErrorReason::LibraryInternal},
    {"CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED", ErrorReason::LibraryInternal},
    {"CUDNN_STATUS_INTERNAL_ERROR_UNEXPECTED_VALUE", ErrorReason::LibraryInternal},
    {"CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED", ErrorReason::HostFull},
    {"CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED", ErrorReason::DeviceOom},
    {"CUDNN_STATUS_INTERNAL_ERROR_BAD_LAUNCH_PARAM", ErrorReason::LibraryInternal},
    {"CUDNN_STATUS_INTERNAL_ERROR_TEXTURE_CREATION_FAILED", ErrorReason::LibraryInternal},
    {"CUDNN_STATUS_EXECUTION_FAILED", ErrorReason::LibraryInternal},
    {"CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER", ErrorReason::LibraryDriverExec},
    {"CUDNN_STATUS_EXECUTION_FAILED_CUBLAS", ErrorReason::LibraryInternal},
    {"CUDNN_STATUS_EXECUTION_FAILED_CUDART", ErrorReason::LibraryInternal},
    {"CUDNN_STATUS_EXECUTION_FAILED_CURAND", ErrorReason::LibraryInternal},
    // 8.x's names (9 keeps them as aliases, but its cudnnGetErrorString says the new ones)
    {"CUDNN_STATUS_ALLOC_FAILED", ErrorReason::DeviceOom},
    {"CUDNN_STATUS_ARCH_MISMATCH", ErrorReason::LibraryRefused},
    {"CUDNN_STATUS_MAPPING_ERROR", ErrorReason::LibraryInternal},
};

// The status token at the start of `text`: its leading run of [A-Z0-9_].
std::string_view leading_token(std::string_view text) {
    std::size_t n = 0;
    const auto in_token = [](char c) { return (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
    while (n < text.size() && in_token(text[n])) ++n;
    return text.substr(0, n);
}

// A library's error strings, longest first: a text is matched by the longest one it starts with that ends at a
// word's end ("unspecified launch failure" is a prefix of "unspecified launch failure in prior launch").
template <typename Code>
struct ErrorStrings {
    std::vector<std::pair<std::string, Code>> by_length;
    std::optional<Code> match(std::string_view text) const {
        for (const auto& [words, code] : by_length) {
            if (!text.starts_with(words)) continue;
            const auto rest = text.substr(words.size());
            if (rest.empty() || rest.front() == ' ' || rest.front() == '(' || rest.front() == '.' ||
                rest.front() == ',' || rest.front() == ';' || rest.front() == ':')
                return code;
        }
        return std::nullopt;
    }
};

template <typename Code>
ErrorStrings<Code> sorted(std::vector<std::pair<std::string, Code>> strings) {
    std::stable_sort(strings.begin(), strings.end(),
                     [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    return {std::move(strings)};
}

// Every runtime enumerator's cudaGetErrorString (no context needed), and every driver enumerator's
// cuGetErrorString through the driver table the engine binds (fb::vmm::error_string).
constexpr cudaError_t kRuntimeErrors[] = {
    cudaSuccess, cudaErrorInvalidValue, cudaErrorMemoryAllocation, cudaErrorInitializationError,
    cudaErrorCudartUnloading, cudaErrorProfilerDisabled, cudaErrorProfilerNotInitialized,
    cudaErrorProfilerAlreadyStarted, cudaErrorProfilerAlreadyStopped, cudaErrorInvalidConfiguration,
    cudaErrorVersionTranslation, cudaErrorInvalidPitchValue, cudaErrorInvalidSymbol, cudaErrorInvalidHostPointer,
    cudaErrorInvalidDevicePointer, cudaErrorInvalidTexture, cudaErrorInvalidTextureBinding,
    cudaErrorInvalidChannelDescriptor, cudaErrorInvalidMemcpyDirection, cudaErrorAddressOfConstant,
    cudaErrorTextureFetchFailed, cudaErrorTextureNotBound, cudaErrorSynchronizationError,
    cudaErrorInvalidFilterSetting, cudaErrorInvalidNormSetting, cudaErrorMixedDeviceExecution,
    cudaErrorNotYetImplemented, cudaErrorMemoryValueTooLarge, cudaErrorStubLibrary, cudaErrorInsufficientDriver,
    cudaErrorCallRequiresNewerDriver, cudaErrorInvalidSurface, cudaErrorDuplicateVariableName,
    cudaErrorDuplicateTextureName, cudaErrorDuplicateSurfaceName, cudaErrorDevicesUnavailable,
    cudaErrorIncompatibleDriverContext, cudaErrorMissingConfiguration, cudaErrorPriorLaunchFailure,
    cudaErrorLaunchMaxDepthExceeded, cudaErrorLaunchFileScopedTex, cudaErrorLaunchFileScopedSurf,
    cudaErrorSyncDepthExceeded, cudaErrorLaunchPendingCountExceeded, cudaErrorInvalidDeviceFunction,
    cudaErrorNoDevice, cudaErrorInvalidDevice, cudaErrorDeviceNotLicensed, cudaErrorSoftwareValidityNotEstablished,
    cudaErrorStartupFailure, cudaErrorInvalidKernelImage, cudaErrorDeviceUninitialized,
    cudaErrorMapBufferObjectFailed, cudaErrorUnmapBufferObjectFailed, cudaErrorArrayIsMapped, cudaErrorAlreadyMapped,
    cudaErrorNoKernelImageForDevice, cudaErrorAlreadyAcquired, cudaErrorNotMapped, cudaErrorNotMappedAsArray,
    cudaErrorNotMappedAsPointer, cudaErrorECCUncorrectable, cudaErrorUnsupportedLimit, cudaErrorDeviceAlreadyInUse,
    cudaErrorPeerAccessUnsupported, cudaErrorInvalidPtx, cudaErrorInvalidGraphicsContext,
    cudaErrorNvlinkUncorrectable, cudaErrorJitCompilerNotFound, cudaErrorUnsupportedPtxVersion,
    cudaErrorJitCompilationDisabled, cudaErrorUnsupportedExecAffinity, cudaErrorUnsupportedDevSideSync,
    cudaErrorContained, cudaErrorInvalidSource, cudaErrorFileNotFound, cudaErrorSharedObjectSymbolNotFound,
    cudaErrorSharedObjectInitFailed, cudaErrorOperatingSystem, cudaErrorInvalidResourceHandle, cudaErrorIllegalState,
    cudaErrorLossyQuery, cudaErrorSymbolNotFound, cudaErrorNotReady, cudaErrorIllegalAddress,
    cudaErrorLaunchOutOfResources, cudaErrorLaunchTimeout, cudaErrorLaunchIncompatibleTexturing,
    cudaErrorPeerAccessAlreadyEnabled, cudaErrorPeerAccessNotEnabled, cudaErrorSetOnActiveProcess,
    cudaErrorContextIsDestroyed, cudaErrorAssert, cudaErrorTooManyPeers, cudaErrorHostMemoryAlreadyRegistered,
    cudaErrorHostMemoryNotRegistered, cudaErrorHardwareStackError, cudaErrorIllegalInstruction,
    cudaErrorMisalignedAddress, cudaErrorInvalidAddressSpace, cudaErrorInvalidPc, cudaErrorLaunchFailure,
    cudaErrorCooperativeLaunchTooLarge, cudaErrorTensorMemoryLeak, cudaErrorNotPermitted, cudaErrorNotSupported,
    cudaErrorSystemNotReady, cudaErrorSystemDriverMismatch, cudaErrorCompatNotSupportedOnDevice,
    cudaErrorMpsConnectionFailed, cudaErrorMpsRpcFailure, cudaErrorMpsServerNotReady, cudaErrorMpsMaxClientsReached,
    cudaErrorMpsMaxConnectionsReached, cudaErrorMpsClientTerminated, cudaErrorCdpNotSupported,
    cudaErrorCdpVersionMismatch, cudaErrorStreamCaptureUnsupported, cudaErrorStreamCaptureInvalidated,
    cudaErrorStreamCaptureMerge, cudaErrorStreamCaptureUnmatched, cudaErrorStreamCaptureUnjoined,
    cudaErrorStreamCaptureIsolation, cudaErrorStreamCaptureImplicit, cudaErrorCapturedEvent,
    cudaErrorStreamCaptureWrongThread, cudaErrorTimeout, cudaErrorGraphExecUpdateFailure, cudaErrorExternalDevice,
    cudaErrorInvalidClusterSize, cudaErrorFunctionNotLoaded, cudaErrorInvalidResourceType,
    cudaErrorInvalidResourceConfiguration, cudaErrorStreamDetached, cudaErrorGraphRecaptureFailure, cudaErrorUnknown,
    cudaErrorApiFailureBase
};
constexpr CUresult kDriverErrors[] = {
    CUDA_SUCCESS, CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_OUT_OF_MEMORY, CUDA_ERROR_NOT_INITIALIZED,
    CUDA_ERROR_DEINITIALIZED, CUDA_ERROR_PROFILER_DISABLED, CUDA_ERROR_PROFILER_NOT_INITIALIZED,
    CUDA_ERROR_PROFILER_ALREADY_STARTED, CUDA_ERROR_PROFILER_ALREADY_STOPPED, CUDA_ERROR_STUB_LIBRARY,
    CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER, CUDA_ERROR_DEVICE_UNAVAILABLE, CUDA_ERROR_NO_DEVICE,
    CUDA_ERROR_INVALID_DEVICE, CUDA_ERROR_DEVICE_NOT_LICENSED, CUDA_ERROR_INVALID_IMAGE, CUDA_ERROR_INVALID_CONTEXT,
    CUDA_ERROR_CONTEXT_ALREADY_CURRENT, CUDA_ERROR_MAP_FAILED, CUDA_ERROR_UNMAP_FAILED, CUDA_ERROR_ARRAY_IS_MAPPED,
    CUDA_ERROR_ALREADY_MAPPED, CUDA_ERROR_NO_BINARY_FOR_GPU, CUDA_ERROR_ALREADY_ACQUIRED, CUDA_ERROR_NOT_MAPPED,
    CUDA_ERROR_NOT_MAPPED_AS_ARRAY, CUDA_ERROR_NOT_MAPPED_AS_POINTER, CUDA_ERROR_ECC_UNCORRECTABLE,
    CUDA_ERROR_UNSUPPORTED_LIMIT, CUDA_ERROR_CONTEXT_ALREADY_IN_USE, CUDA_ERROR_PEER_ACCESS_UNSUPPORTED,
    CUDA_ERROR_INVALID_PTX, CUDA_ERROR_INVALID_GRAPHICS_CONTEXT, CUDA_ERROR_NVLINK_UNCORRECTABLE,
    CUDA_ERROR_JIT_COMPILER_NOT_FOUND, CUDA_ERROR_UNSUPPORTED_PTX_VERSION, CUDA_ERROR_JIT_COMPILATION_DISABLED,
    CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY, CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC, CUDA_ERROR_CONTAINED,
    CUDA_ERROR_INVALID_SOURCE, CUDA_ERROR_FILE_NOT_FOUND, CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND,
    CUDA_ERROR_SHARED_OBJECT_INIT_FAILED, CUDA_ERROR_OPERATING_SYSTEM, CUDA_ERROR_INVALID_HANDLE,
    CUDA_ERROR_ILLEGAL_STATE, CUDA_ERROR_LOSSY_QUERY, CUDA_ERROR_NOT_FOUND, CUDA_ERROR_NOT_READY,
    CUDA_ERROR_ILLEGAL_ADDRESS, CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, CUDA_ERROR_LAUNCH_TIMEOUT,
    CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING, CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED,
    CUDA_ERROR_PEER_ACCESS_NOT_ENABLED, CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE, CUDA_ERROR_CONTEXT_IS_DESTROYED,
    CUDA_ERROR_ASSERT, CUDA_ERROR_TOO_MANY_PEERS, CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED,
    CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED, CUDA_ERROR_HARDWARE_STACK_ERROR, CUDA_ERROR_ILLEGAL_INSTRUCTION,
    CUDA_ERROR_MISALIGNED_ADDRESS, CUDA_ERROR_INVALID_ADDRESS_SPACE, CUDA_ERROR_INVALID_PC, CUDA_ERROR_LAUNCH_FAILED,
    CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE, CUDA_ERROR_TENSOR_MEMORY_LEAK, CUDA_ERROR_NOT_PERMITTED,
    CUDA_ERROR_NOT_SUPPORTED, CUDA_ERROR_SYSTEM_NOT_READY, CUDA_ERROR_SYSTEM_DRIVER_MISMATCH,
    CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE, CUDA_ERROR_MPS_CONNECTION_FAILED, CUDA_ERROR_MPS_RPC_FAILURE,
    CUDA_ERROR_MPS_SERVER_NOT_READY, CUDA_ERROR_MPS_MAX_CLIENTS_REACHED, CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED,
    CUDA_ERROR_MPS_CLIENT_TERMINATED, CUDA_ERROR_CDP_NOT_SUPPORTED, CUDA_ERROR_CDP_VERSION_MISMATCH,
    CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, CUDA_ERROR_STREAM_CAPTURE_INVALIDATED, CUDA_ERROR_STREAM_CAPTURE_MERGE,
    CUDA_ERROR_STREAM_CAPTURE_UNMATCHED, CUDA_ERROR_STREAM_CAPTURE_UNJOINED, CUDA_ERROR_STREAM_CAPTURE_ISOLATION,
    CUDA_ERROR_STREAM_CAPTURE_IMPLICIT, CUDA_ERROR_CAPTURED_EVENT, CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD,
    CUDA_ERROR_TIMEOUT, CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE, CUDA_ERROR_EXTERNAL_DEVICE,
    CUDA_ERROR_INVALID_CLUSTER_SIZE, CUDA_ERROR_FUNCTION_NOT_LOADED, CUDA_ERROR_INVALID_RESOURCE_TYPE,
    CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION, CUDA_ERROR_KEY_ROTATION, CUDA_ERROR_STREAM_DETACHED,
    CUDA_ERROR_GRAPH_RECAPTURE_FAILURE, CUDA_ERROR_UNKNOWN
};

const ErrorStrings<cudaError_t>& runtime_strings() {
    static const auto strings = [] {
        std::vector<std::pair<std::string, cudaError_t>> out;
        for (const auto code : kRuntimeErrors)
            if (const char* text = cudaGetErrorString(code); text != nullptr && *text != '\0')
                out.emplace_back(text, code);
        return sorted(std::move(out));
    }();
    return strings;
}

const ErrorStrings<CUresult>& driver_strings() {
    static const auto strings = [] {
        std::vector<std::pair<std::string, CUresult>> out;
        for (const auto code : kDriverErrors)
            // (error_string says "CUresult <n>" for a code the driver has no text for, or with no driver bound)
            if (auto text = fb::vmm::error_string(code); !text.starts_with("CUresult "))
                out.emplace_back(std::move(text), code);
        return sorted(std::move(out));
    }();
    return strings;
}

// What a plain c10::Error's message says of a library it came from (its first line, as TORCH_CHECK wrote it).
ErrorReason foreign_library_reason(std::string_view head) {
    constexpr std::string_view cuda = "CUDA error: ";
    constexpr std::string_view driver = "CUDA driver error: ";
    constexpr std::string_view cudnn = "cuDNN error: ";
    if (head.starts_with(cudnn)) {
        const auto token = leading_token(head.substr(cudnn.size()));
        for (const auto& row : kCudnnNames)
            if (row.name == token) return row.reason;
        return ErrorReason::Invariant;
    }
    if (head.starts_with(driver)) {
        if (const auto code = driver_strings().match(head.substr(driver.size()))) return cu_result_reason(*code);
        return ErrorReason::CudaJobFault;
    }
    if (head.starts_with(cuda)) {
        const auto rest = head.substr(cuda.size());
        if (rest.starts_with("CUBLAS_STATUS_")) {   // TORCH_CUDABLAS_CHECK: "CUDA error: <status> when calling `...`"
            const auto token = leading_token(rest);
            for (const auto& row : kCublasNames)
                if (row.name == token) return library_status_reason(Library::Cublas, row.status);
            return ErrorReason::CudaJobFault;
        }
        if (const auto code = runtime_strings().match(rest)) return cuda_error_reason(*code);
        return ErrorReason::CudaJobFault;
    }
    return ErrorReason::Invariant;   // a TORCH_CHECK of the engine's or torch's own
}

std::string first_line(std::string_view text) {
    return std::string(text.substr(0, text.find('\n')));
}

// One WARN per distinct first line of an unclassified failure (up to 256), so its throw site is found.
void say_unclassified(const std::string& what) noexcept {
    try {
        static std::mutex mu;
        static std::unordered_set<std::string> said;
        auto head = first_line(what).substr(0, 200);
        {
            std::lock_guard<std::mutex> lock(mu);
            if (said.size() >= 256 || !said.insert(head).second) return;
        }
        spdlog::warn("[failure] unclassified (no reason at its throw site; give it one): {}", head);
    } catch (...) {
        // (a warning that cannot be said changes nothing about the failure)
    }
}

}  // namespace

LibraryFailure::LibraryFailure(Library library, int status, const std::string& message)
    : JobFailure(library_status_reason(library, status), message), library_(library), status_(status) {}

ErrorReason library_status_reason(Library library, int status) noexcept {
    switch (library) {
        case Library::Cublas: return cublas_status_reason(static_cast<cublasStatus_t>(status));
        case Library::Nvenc: return nvenc_status_reason(static_cast<NVENCSTATUS>(status));
    }
    return ErrorReason::Invariant;
}

ErrorReason cuda_error_reason(int cuda_error) noexcept {
    switch (static_cast<cudaError_t>(cuda_error)) {
        case cudaSuccess:
            return ErrorReason::Invariant;
        case cudaErrorMemoryAllocation:
            return ErrorReason::DeviceOom;
        case cudaErrorUnknown:
            return ErrorReason::CudaTransient;
        case cudaErrorPriorLaunchFailure: case cudaErrorContained: case cudaErrorIllegalAddress:
        case cudaErrorLaunchTimeout: case cudaErrorAssert: case cudaErrorHardwareStackError:
        case cudaErrorIllegalInstruction: case cudaErrorMisalignedAddress: case cudaErrorInvalidAddressSpace:
        case cudaErrorInvalidPc: case cudaErrorLaunchFailure:
            return ErrorReason::CudaStickyFault;
        case cudaErrorCudartUnloading: case cudaErrorStubLibrary: case cudaErrorInsufficientDriver:
        case cudaErrorCallRequiresNewerDriver: case cudaErrorDevicesUnavailable:
        case cudaErrorIncompatibleDriverContext: case cudaErrorNoDevice: case cudaErrorECCUncorrectable:
        case cudaErrorNvlinkUncorrectable: case cudaErrorSystemNotReady: case cudaErrorSystemDriverMismatch:
            return ErrorReason::HardwareFault;
        case cudaErrorDeviceUninitialized: case cudaErrorContextIsDestroyed:
            return ErrorReason::CudaContextInvalid;
        case cudaErrorJitCompilerNotFound: case cudaErrorFileNotFound: case cudaErrorSharedObjectSymbolNotFound:
        case cudaErrorSymbolNotFound:
            return ErrorReason::KernelUnavailable;
        case cudaErrorInvalidValue: case cudaErrorInitializationError: case cudaErrorProfilerDisabled:
        case cudaErrorProfilerNotInitialized: case cudaErrorProfilerAlreadyStarted:
        case cudaErrorProfilerAlreadyStopped: case cudaErrorInvalidConfiguration: case cudaErrorVersionTranslation:
        case cudaErrorInvalidPitchValue: case cudaErrorInvalidSymbol: case cudaErrorInvalidHostPointer:
        case cudaErrorInvalidDevicePointer: case cudaErrorInvalidTexture: case cudaErrorInvalidTextureBinding:
        case cudaErrorInvalidChannelDescriptor: case cudaErrorInvalidMemcpyDirection:
        case cudaErrorAddressOfConstant: case cudaErrorTextureFetchFailed: case cudaErrorTextureNotBound:
        case cudaErrorSynchronizationError: case cudaErrorInvalidFilterSetting: case cudaErrorInvalidNormSetting:
        case cudaErrorMixedDeviceExecution: case cudaErrorNotYetImplemented: case cudaErrorMemoryValueTooLarge:
        case cudaErrorInvalidSurface: case cudaErrorDuplicateVariableName: case cudaErrorDuplicateTextureName:
        case cudaErrorDuplicateSurfaceName: case cudaErrorMissingConfiguration: case cudaErrorLaunchMaxDepthExceeded:
        case cudaErrorLaunchFileScopedTex: case cudaErrorLaunchFileScopedSurf: case cudaErrorSyncDepthExceeded:
        case cudaErrorLaunchPendingCountExceeded: case cudaErrorInvalidDeviceFunction: case cudaErrorInvalidDevice:
        case cudaErrorDeviceNotLicensed: case cudaErrorSoftwareValidityNotEstablished: case cudaErrorStartupFailure:
        case cudaErrorInvalidKernelImage: case cudaErrorMapBufferObjectFailed: case cudaErrorUnmapBufferObjectFailed:
        case cudaErrorArrayIsMapped: case cudaErrorAlreadyMapped: case cudaErrorNoKernelImageForDevice:
        case cudaErrorAlreadyAcquired: case cudaErrorNotMapped: case cudaErrorNotMappedAsArray:
        case cudaErrorNotMappedAsPointer: case cudaErrorUnsupportedLimit: case cudaErrorDeviceAlreadyInUse:
        case cudaErrorPeerAccessUnsupported: case cudaErrorInvalidPtx: case cudaErrorInvalidGraphicsContext:
        case cudaErrorUnsupportedPtxVersion: case cudaErrorJitCompilationDisabled:
        case cudaErrorUnsupportedExecAffinity: case cudaErrorUnsupportedDevSideSync: case cudaErrorInvalidSource:
        case cudaErrorSharedObjectInitFailed: case cudaErrorOperatingSystem: case cudaErrorInvalidResourceHandle:
        case cudaErrorIllegalState: case cudaErrorLossyQuery: case cudaErrorNotReady:
        case cudaErrorLaunchOutOfResources: case cudaErrorLaunchIncompatibleTexturing:
        case cudaErrorPeerAccessAlreadyEnabled: case cudaErrorPeerAccessNotEnabled: case cudaErrorSetOnActiveProcess:
        case cudaErrorTooManyPeers: case cudaErrorHostMemoryAlreadyRegistered: case cudaErrorHostMemoryNotRegistered:
        case cudaErrorCooperativeLaunchTooLarge: case cudaErrorTensorMemoryLeak: case cudaErrorNotPermitted:
        case cudaErrorNotSupported: case cudaErrorCompatNotSupportedOnDevice: case cudaErrorMpsConnectionFailed:
        case cudaErrorMpsRpcFailure: case cudaErrorMpsServerNotReady: case cudaErrorMpsMaxClientsReached:
        case cudaErrorMpsMaxConnectionsReached: case cudaErrorMpsClientTerminated: case cudaErrorCdpNotSupported:
        case cudaErrorCdpVersionMismatch: case cudaErrorStreamCaptureUnsupported:
        case cudaErrorStreamCaptureInvalidated: case cudaErrorStreamCaptureMerge:
        case cudaErrorStreamCaptureUnmatched: case cudaErrorStreamCaptureUnjoined:
        case cudaErrorStreamCaptureIsolation: case cudaErrorStreamCaptureImplicit: case cudaErrorCapturedEvent:
        case cudaErrorStreamCaptureWrongThread: case cudaErrorTimeout: case cudaErrorGraphExecUpdateFailure:
        case cudaErrorExternalDevice: case cudaErrorInvalidClusterSize: case cudaErrorFunctionNotLoaded:
        case cudaErrorInvalidResourceType: case cudaErrorInvalidResourceConfiguration: case cudaErrorStreamDetached:
        case cudaErrorGraphRecaptureFailure: case cudaErrorApiFailureBase:
            return ErrorReason::CudaJobFault;
    }
    return ErrorReason::CudaJobFault;   // (a number this CUDA does not name)
}

Failure failure_of(const std::exception& error) noexcept {
    Failure out;
    try {
        out.message = error.what();
        if (const auto* job = dynamic_cast<const JobFailure*>(&error)) {
            out.reason = job->reason();
        } else if (const auto* arena = dynamic_cast<const ArenaOutOfMemory*>(&error)) {
            out.reason = arena->capacity() ? ErrorReason::ArenaRefusalCapacity : ErrorReason::ArenaRefusalByteGate;
        } else if (dynamic_cast<const c10::OutOfMemoryError*>(&error) != nullptr) {
            out.reason = ErrorReason::DeviceOom;
        } else if (const auto* accelerator = dynamic_cast<const c10::AcceleratorError*>(&error)) {
            out.reason = cuda_error_reason(accelerator->get_error_code());
        } else if (const auto* torch = dynamic_cast<const c10::Error*>(&error)) {
            out.reason = foreign_library_reason(first_line(torch->what_without_backtrace()));
        } else if (dynamic_cast<const std::bad_alloc*>(&error) != nullptr) {
            out.reason = ErrorReason::HostFull;
        } else if (dynamic_cast<const std::logic_error*>(&error) != nullptr) {
            out.reason = ErrorReason::Invariant;
        } else {
            out.reason = ErrorReason::Unclassified;
            say_unclassified(out.message);
        }
    } catch (...) {
        // (only the message's copy can throw: the reason stands without it)
    }
    return out;
}

Failure classify_failure(std::exception_ptr error) noexcept {
    try {
        if (error) std::rethrow_exception(error);
    } catch (const std::exception& e) {
        return failure_of(e);
    } catch (...) {
    }
    Failure out;
    try {
        out.message = "unknown";
        say_unclassified("a thrown value that is not a std::exception");
    } catch (...) {
    }
    return out;
}

}  // namespace foxburrow
