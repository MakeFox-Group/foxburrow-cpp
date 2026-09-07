# SageAttention3 (Blackwell FP4 attention) -- its own target because the
# kernels REQUIRE compute_120a (tcgen05); the libtorch-injected plain
# -gencode sm_120 in CMAKE_CUDA_FLAGS would fail on them, so this directory
# scrubs those flags and pins CUDA_ARCHITECTURES to 120a. Compiles on any
# box with CUDA >= 12.8; at runtime foxburrow::sage3::available() gates on
# an actual sm120/121 device.

# VENDORED CODE IS EXEMPT FROM THE WARNING CONTRACT, and only this directory.
#
# Restored after ecec347. SageAttention3 is an upstream drop and CUTLASS is
# FETCHED into build/_deps at configure time -- there is no file in this
# repository to correct, so "fix the diagnostic at its source" has no source
# to reach. Under the strict contract the build fails inside CUTLASS headers
# on deprecated implicit captures, and each nvcc release adds more.
#
# Our own sources are untouched by this: they keep -Wall -Wextra -Wpedantic
# -Werror, which is where the contract is meant to bite. The debuggability
# flags are re-added because they are ours, not the warning policy's.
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
    # The kernels and CUTLASS capture structured bindings in lambdas.
    # Compile that C++20 source as C++20, inheriting the shared warning policy.
    CXX_STANDARD 20
    CUDA_STANDARD 20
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
)

# COMPILE_WARNING_AS_ERROR is a TARGET property, so clearing the directory's
# COMPILE_OPTIONS above does not touch it and -Werror survives on its own.
set_target_properties(foxburrow_sage3 PROPERTIES COMPILE_WARNING_AS_ERROR OFF)

target_compile_definitions(foxburrow_sage3 PRIVATE
    QBLKSIZE=128 KBLKSIZE=128 CTA256 DQINRMEM EXECMODE=0 NDEBUG
)
target_link_libraries(foxburrow_sage3 PRIVATE torch ${TORCH_LIBRARIES})
