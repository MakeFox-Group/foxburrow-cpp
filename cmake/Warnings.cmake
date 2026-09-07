# Shared compiler policy for the daemon, diagnostics, CUDA kernels and tests.
# Fix diagnostics where they originate; do not downgrade vendored directories.
set(CMAKE_COMPILE_WARNING_AS_ERROR ON)
set(CMAKE_WARN_DEPRECATED ON CACHE BOOL "Report deprecated CMake usage" FORCE)
set(CMAKE_ERROR_DEPRECATED ON CACHE BOOL "Reject deprecated CMake usage" FORCE)
set(CMAKE_SUPPRESS_DEVELOPER_WARNINGS OFF CACHE INTERNAL "Report CMake developer warnings" FORCE)
set(CMAKE_SUPPRESS_DEVELOPER_ERRORS OFF CACHE INTERNAL "Reject CMake developer warnings" FORCE)

add_compile_options(
    "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic;-Werror>"
    "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4;/WX>"
    "$<$<COMPILE_LANG_AND_ID:CUDA,Clang>:-Wall;-Wextra;-Wpedantic;-Werror>"
    # NVCC emits host C++ containing its own GNU line markers and CUDA
    # extensions; ISO pedantic checks apply to source C++, not this intermediate.
    "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Werror=all-warnings;-Xcompiler=-Wall,-Wextra,-Werror;-Xptxas=--warning-as-error>"
)
