#pragma once

// FB_CHECK_REASON: TORCH_CHECK with the failure's reason attached (plan DESIGN 9.2 §1, Appendix A). The message
// is built exactly as TORCH_CHECK builds it (c10::str of the arguments), so the text the user and the logs see
// is unchanged; the throw is a JobFailure carrying `reason`, which classify_failure reads by type. A check
// without a reason stays TORCH_CHECK: a plain c10::Error is an invariant by its type.

#include "foxburrow/failure.hpp"

#include <c10/macros/Macros.h>
#include <c10/util/Exception.h>
#include <c10/util/StringUtil.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>

#define FB_CHECK_REASON(cond, reason, ...)                                              \
    do {                                                                                \
        if (C10_UNLIKELY(!(cond)))                                                      \
            throw ::foxburrow::JobFailure((reason), ::c10::str(__VA_ARGS__));           \
    } while (false)

namespace foxburrow {

// A CUDA call that failed, thrown as torch's own CUDA error: c10::AcceleratorError carries the code, which
// classify_failure reads (cuda_error_reason), so a sticky or hardware fault keeps its card effect whatever the
// words around it. `code` is a cudaError_t, or a CUresult (the driver's codes share the runtime's numbers and
// meanings: plan DESIGN 9.2 E1). The text is "<what>: <the runtime's words for the code>", as these throws
// have always said it, or the caller's `words` for it (the driver's own string, which names a driver-only code
// the runtime does not).
[[noreturn]] inline void throw_cuda_error(int code, const std::string& what, const char* words = nullptr) {
    throw c10::AcceleratorError({__func__, __FILE__, static_cast<std::uint32_t>(__LINE__)}, code,
                                what + ": " + (words != nullptr ? words
                                                                : cudaGetErrorString(static_cast<cudaError_t>(code))));
}

}  // namespace foxburrow
