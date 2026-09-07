# SageAttention3 (Blackwell FP4 attention) -- its own target because the
# kernels REQUIRE compute_120a (tcgen05); the libtorch-injected plain
# -gencode sm_120 in CMAKE_CUDA_FLAGS would fail on them, so this directory
# scrubs those flags and pins CUDA_ARCHITECTURES to 120a. Compiles on any
# box with CUDA >= 12.8; at runtime foxburrow::sage3::available() gates on
# an actual sm120/121 device.

# VENDORED CODE IS EXEMPT FROM THE WARNING CONTRACT, and only this directory.
#
# SageAttention3 and CUTLASS are upstream sources we do not author and must not
# edit. cmake/Warnings.cmake adds -Wall -Wextra -Wpedantic -Werror and
# -Werror=all-warnings as a DIRECTORY property inherited here, which turns
# their ordinary notes -- C++20 captures in a C++17 target, dozens of signed
# conversions -- into hard build failures. Suppressing them one diagnostic
# number at a time is a treadmill: each nvcc release finds more.
#
# Clearing the inherited COMPILE_OPTIONS for THIS directory keeps every warning
# an error in our own sources, where the contract is meant to bite, and stops it
# at the vendored boundary. The debuggability flags are re-added below because
# they are ours, not the warning policy's.
set_directory_properties(PROPERTIES COMPILE_OPTIONS "")
add_compile_options($<$<CONFIG:Release>:-g1> $<$<CONFIG:Release>:-fno-omit-frame-pointer>)

# Directory-scoped: strip -gencode/-arch tokens libtorch pushed into the
# global CUDA flags. Shadowing the variable here does not affect the parent.
string(REGEX REPLACE "-gencode[= ]arch=[^ ]+" "" _sage3_cuda_flags "${CMAKE_CUDA_FLAGS}")
set(CMAKE_CUDA_FLAGS "${_sage3_cuda_flags}")

include(FetchContent)
FetchContent_Declare(cutlass_sage3
    GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
    GIT_TAG        v4.7.0
    GIT_SHALLOW    TRUE
    SOURCE_SUBDIR include  # consume headers without configuring CUTLASS examples
)
FetchContent_MakeAvailable(cutlass_sage3)

add_library(foxburrow_sage3 OBJECT
    api.cu
    fp4_quantization_4d.cu
    sage3_glue.cu
)
set_target_properties(foxburrow_sage3 PROPERTIES
    CUDA_ARCHITECTURES "120a"
    CXX_STANDARD 17
    CUDA_STANDARD 17
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(foxburrow_sage3 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${cutlass_sage3_SOURCE_DIR}/include
    ${cutlass_sage3_SOURCE_DIR}/tools/util/include
)
target_compile_options(foxburrow_sage3 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
    $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_HALF_OPERATORS__>
    $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_HALF_CONVERSIONS__>
    $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_BFLOAT16_OPERATORS__>
    $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_BFLOAT16_CONVERSIONS__>
    $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_BFLOAT162_OPERATORS__>
    $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_BFLOAT162_CONVERSIONS__>
    # 3357 "capturing structured bindings is a C++20 feature": SageAttention
    # and CUTLASS are VENDORED and this target is pinned to C++17 on purpose,
    # so upstream's C++20-isms are diagnosed here. The build contract's
    # -Werror=all-warnings turns that note into a hard failure of code we do
    # not author and must not edit. Suppressed for THIS target and THIS
    # diagnostic only -- our own sources keep every warning as an error.
    $<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=3357>
)
# The other half of the vendored exemption: CMAKE_COMPILE_WARNING_AS_ERROR is
# a TARGET property, so clearing the directory's COMPILE_OPTIONS above does
# not touch it and -Werror survived on its own.
set_target_properties(foxburrow_sage3 PROPERTIES COMPILE_WARNING_AS_ERROR OFF)

target_compile_definitions(foxburrow_sage3 PRIVATE
    QBLKSIZE=128 KBLKSIZE=128 CTA256 DQINRMEM EXECMODE=0 NDEBUG
)
target_link_libraries(foxburrow_sage3 PRIVATE torch ${TORCH_LIBRARIES})
