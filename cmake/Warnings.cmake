# Shared compiler policy for the daemon, diagnostics, CUDA kernels and tests.
# Fix diagnostics where they originate; do not downgrade vendored directories.
set(CMAKE_COMPILE_WARNING_AS_ERROR ON)
set(CMAKE_WARN_DEPRECATED ON CACHE BOOL "Report deprecated CMake usage" FORCE)
set(CMAKE_ERROR_DEPRECATED ON CACHE BOOL "Reject deprecated CMake usage" FORCE)
set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS OFF CACHE INTERNAL "Report CMake developer warnings" FORCE)
set(CMAKE_SUPPRESS_DEVELOPER_ERRORS OFF CACHE INTERNAL "Reject CMake developer warnings" FORCE)

add_compile_options(
    "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic;-Werror>"
    # -Warray-bounds stays a WARNING, not an error, on GCC. Its verdicts differ
    # by GCC minor version: glucose's compiler accepts the tree, carbohydrate's
    # 15.3.1 rejects `sizes().vec().back()` at four sites as "subscript -1 of
    # long[1152921504606846975]" -- a vector it cannot see is non-empty -- and
    # fires INSIDE libtorch's own ivalue_inl.h, which is -isystem and not ours
    # to fix. Every other warning remains fatal; this one still prints.
    "$<$<COMPILE_LANG_AND_ID:CXX,GNU>:-Wno-error=array-bounds>"
    "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4;/WX>"
    "$<$<COMPILE_LANG_AND_ID:CUDA,Clang>:-Wall;-Wextra;-Wpedantic;-Werror>"
    # NVCC emits host C++ containing its own GNU line markers and CUDA
    # extensions; ISO pedantic checks apply to source C++, not this intermediate.
    "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Werror=all-warnings;-Xcompiler=-Wall,-Wextra,-Werror;-Xptxas=--warning-as-error>"
    # 20208 ("'long double' is treated as 'double' in device code"): under C++20 fmt (spdlog's) checks
    # every format string at compile time in consteval code that instantiates its long double formatter;
    # --expt-relaxed-constexpr makes nvcc front-end-check that host-only code as device code. It is not
    # ours to fix and never runs on a device; no kernel of ours uses long double.
    "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcudafe=--diag_suppress=20208>"
)
