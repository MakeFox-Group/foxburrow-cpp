cmake_minimum_required(VERSION 3.27)

# CMP0167: the bundled FindBoost module is gone; Boost ships its own config.
# Declared explicitly rather than left to default, because the build contract
# in cmake/Warnings.cmake sets CMAKE_ERROR_DEPRECATED, which promotes the
# "policy not set" notice to a hard configure failure -- the tree did not
# configure at all until this was stated. NEW is the real fix, not a
# suppression: Boost 1.90 installs BoostConfig.cmake, so find_package resolves
# through the upstream config and keeps working when the module stays removed.
if(POLICY CMP0167)
    cmake_policy(SET CMP0167 NEW)
endif()

# CUDA toolchain MUST be configured before project(LANGUAGES CUDA), otherwise
# CMake's CUDA compiler detection runs without nvcc on PATH and without an
# arch list, then fails to identify the compiler. Both vars are repeated
# (idempotent) lower down for clarity.
if(NOT DEFINED CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # 86  — Ampere (RTX 30-series, e.g. the 3090 Ti in Maltose)
    # 89  — Ada Lovelace (RTX 40-series)
    # 120 — Blackwell consumer (RTX 50-series)
    #
    # 86 is NOT optional just because 89 and 120 are present: a `-virtual`
    # entry ships PTX that JITs FORWARD to newer architectures only, never
    # backward to an older one. Without an 86 image an Ampere card has no
    # executable code for any custom kernel here at all — it runs stock
    # libtorch fine and then dies the moment it reaches one of ours with
    # "no kernel image is available for execution on the device", which the
    # sticky-context rule turns into that GPU being offline until restart.
    # That is exactly how Maltose silently lost its fastest card.
    #
    # 120a, not 120: the RTX 50 cards' code is built for sm_120a, whose arch-specific
    # instructions include the block-scaled FP8 MMA -- the only FP8 form with an fp32
    # accumulator those GeForce cards run at full rate (sdxl_fp8_gemm_kernels.cuh mma_e4m3).
    # sm_120a code runs on every CC 12.0 card (RTX 5070/5080/5090); 120-virtual stays for
    # later architectures. A CC 12.1+ part (GB10, later 12.x) has no matching image now: the
    # driver compiles the compute_120 PTX at load (a slow first start, cached after), and that
    # PTX takes the plain half-rate FP8 form -- correct, slower. Add 121a-real if one joins.
    set(CMAKE_CUDA_ARCHITECTURES 86-real 89-real 120a-real 120-virtual)
endif()

# CUDA HOST COMPILER — decided BEFORE project(), because that is where CMake
# identifies the CUDA compiler and nvcc hard-refuses a gcc newer than it knows
# (CUDA 13: "gcc versions later than 15 are not supported"). The fleet spans
# Fedora 41/42/44 => gcc 14/15/16, so on F44 configure died and that box needed
# a hand-passed -DCMAKE_CUDA_HOST_COMPILER -- a per-machine deviation, which is
# exactly what must not exist. Probe the default c++ directly (CMAKE_CXX_COMPILER
# does not exist yet here) and, if it is too new, use the newest installed g++
# nvcc accepts for BOTH C++ and the nvcc host pass -- Fedora ships g++-15 beside
# 16 for this. Override either with -DCMAKE_CXX_COMPILER / -DCMAKE_CUDA_HOST_COMPILER.
if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
    find_program(_fb_default_cxx NAMES $ENV{CXX} c++ g++)
    if(_fb_default_cxx)
        execute_process(COMMAND ${_fb_default_cxx} -dumpversion
                        OUTPUT_VARIABLE _fb_cxx_ver OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        string(REGEX MATCH "^[0-9]+" _fb_cxx_major "${_fb_cxx_ver}")
        if(_fb_cxx_major AND _fb_cxx_major GREATER 15)
            foreach(_v 15 14 13)
                find_program(_fb_hostcxx "g++-${_v}")
                find_program(_fb_hostcc  "gcc-${_v}")
                if(_fb_hostcxx)
                    set(CMAKE_CUDA_HOST_COMPILER "${_fb_hostcxx}" CACHE FILEPATH "nvcc host compiler")
                    if(NOT DEFINED CMAKE_CXX_COMPILER)
                        set(CMAKE_CXX_COMPILER "${_fb_hostcxx}" CACHE FILEPATH "C++ compiler")
                    endif()
                    if(_fb_hostcc AND NOT DEFINED CMAKE_C_COMPILER)
                        set(CMAKE_C_COMPILER "${_fb_hostcc}" CACHE FILEPATH "C compiler")
                    endif()
                    message(STATUS "default c++ is ${_fb_cxx_ver} (too new for nvcc) -> using ${_fb_hostcxx}")
                    break()
                endif()
            endforeach()
        endif()
    endif()
endif()

project(foxburrow LANGUAGES CXX CUDA)

include(cmake/Warnings.cmake)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Release defaults to -O3 -DNDEBUG. Layer LTO on top.
#
# DEBUGGABILITY: Release also carries -g and keeps frame pointers.
#
# A full core is useless here and always will be — the host checkpoint cache is
# tens of GB of ANONYMOUS memory ([caches] checkpoint_gib), and coredump_filter
# already excludes file-backed pages, so there is nothing left to trim. Prod's
# 2026-07-19 core was 14.5 GB, truncated, and gdb could not even walk its
# shared-library list. So diagnosis has to happen IN-PROCESS, at the moment of
# death, which needs symbols and walkable frames:
#
#   -g1                      line tables + function descriptions: exactly what a
#                            BACKTRACE needs, without the local-variable DWARF
#                            that full -g emits. Full -g took this binary from
#                            14.8 MB to 386 MB, which is a lot to ship around a
#                            fleet for information no crash handler reads. Does
#                            not change codegen or speed either way.
#   -fno-omit-frame-pointer  makes the stack walkable at -O3. backtrace() falls
#                            back to CFI without it, which loses frames through
#                            inlined/optimised code — exactly the frames worth
#                            having. ~1% cost, worth it on a daemon that has
#                            aborted five times with zero evidence.
#
# Strip at packaging time if binary size ever matters; do NOT drop these to get
# a smaller build.
add_compile_options($<$<CONFIG:Release>:-g1> $<$<CONFIG:Release>:-fno-omit-frame-pointer>)

include(CheckIPOSupported)
# FB_LTO: opt-out for boxes whose toolchain miscompiles our LTO build.
# Carbohydrate (Fedora 43, gcc 15.x) dies in lto1 with "decompressed stream:
# Data corruption detected" at final link -- an internal compiler error, not a
# code problem. Default ON: every other box keeps the LTO binary.
option(FB_LTO "Enable LTO/IPO when the toolchain supports it" ON)
check_ipo_supported(RESULT _has_lto OUTPUT _lto_err)
if(NOT FB_LTO)
    set(_has_lto FALSE)
    set(_lto_err "disabled by -DFB_LTO=OFF")
endif()
if(_has_lto)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
    message(STATUS "LTO/IPO enabled")
else()
    message(STATUS "LTO/IPO not available: ${_lto_err}")
endif()

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

# C++20 like the host code: the CUDA sources share the plan system's headers (std::span, defaulted
# comparisons). The fleet's nvcc is 13.x, which supports it.
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# libtorch — 2.13 is REQUIRED (the allocator overrides markCaptureBegin /
# markCaptureEnd / allocateWithAddress, which do not exist before it).
#
# Prefer an explicit ~/libtorch-2.13 over the ~/libtorch symlink: the symlink is
# whatever a given box was last pointed at, and a fleet spanning several boxes
# WILL drift. Sucrose/glucose were on 2.13 while maltose's symlink still pointed
# at 2.12, so the same commit built on two machines and not the third, failing
# deep in unrelated headers rather than saying "wrong libtorch". Override with
# -DTorch_DIR=... when you genuinely want another one.
if(NOT DEFINED Torch_DIR)
    if(EXISTS "$ENV{HOME}/libtorch-2.13/share/cmake/Torch")
        set(Torch_DIR "$ENV{HOME}/libtorch-2.13/share/cmake/Torch")
    else()
        set(Torch_DIR "$ENV{HOME}/libtorch/share/cmake/Torch")
    endif()
endif()
# NOTE (CORRECTED 2026-08-28): find_package(Torch) forces
# CMAKE_CUDA_ARCHITECTURES to OFF and injects its OWN auto-detected -gencode
# flags into CMAKE_CUDA_FLAGS, so the list set above was INERT — every .cu got
# only the arches of whatever cards sat in the box at first configure, cached
# forever as CUDA_GPU_DETECT_OUTPUT (a later `cmake --build` never re-probes).
#
# "Each burrow builds for its own cards" was the stated intent, but the fleet
# does not work that way: the deploy recipe SCPs ONE binary built on glucose
# (a single cc12.0 5090) to every host. Measured on glucose 2026-08-28: every
# kernel compiled `-gencode arch=compute_120,code=sm_120` and nothing else —
# so on maltose's cc8.6 3090 Ti and cc8.9 4070-class cards our kernels have no
# executable image at all. That is the "no kernel image is available" errors
# (46 in one 6 h maltose window, exclusively on the non-Blackwell cards) and
# the long-standing "fp8 warm-up fails on 6/9 maltose cards" mystery.
#
# Reassert the list AFTER Torch has had its say, stripping the injected
# -gencode tokens first — the same mechanism src/sage/sage3/CMakeLists.txt
# already uses for its own target, lifted to cover every CUDA target here.
# TORCH_CUDA_ARCH_LIST still wins when explicitly set, for cross-builds.
find_package(Torch REQUIRED)

if(NOT DEFINED CACHE{TORCH_CUDA_ARCH_LIST} AND NOT DEFINED ENV{TORCH_CUDA_ARCH_LIST})
    string(REGEX REPLACE "-gencode[= ]arch=[^ ]+" "" CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")
    set(CMAKE_CUDA_ARCHITECTURES 86-real 89-real 120a-real 120-virtual)
    message(STATUS "CUDA archs reasserted after Torch: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

# SAY IT HERE, not 200 compiler errors later. Building against < 2.13 fails in
# cuda_allocator.hpp ("marked override, but does not override") and, because
# libtorch's bundled fmt also moves between releases, in the distro's spdlog
# headers too — neither of which names the actual problem.
get_filename_component(_fb_torch_root "${Torch_DIR}/../../.." ABSOLUTE)
set(_fb_torch_ver "unknown")
if(EXISTS "${_fb_torch_root}/build-version")
    file(READ "${_fb_torch_root}/build-version" _fb_torch_ver)
    string(STRIP "${_fb_torch_ver}" _fb_torch_ver)
endif()
message(STATUS "libtorch: ${_fb_torch_root} (${_fb_torch_ver})")
if(_fb_torch_ver MATCHES "^([0-9]+)\\.([0-9]+)")
    if("${CMAKE_MATCH_1}.${CMAKE_MATCH_2}" VERSION_LESS "2.13")
        message(FATAL_ERROR
            "libtorch ${_fb_torch_ver} at ${_fb_torch_root} is too old — 2.13+ required "
            "(the allocator overrides markCaptureBegin/markCaptureEnd/allocateWithAddress, "
            "added in 2.13). Install libtorch-2.13 and re-run cmake, or pass "
            "-DTorch_DIR=<path>/share/cmake/Torch for a newer one.")
    endif()
endif()

# The CCCL LibTorch's CUDA kernels were built with: its build-version's +cuXYZ names CUDA X.Y's toolkit.
# src/torch_cub_sizes.cu asks CUB's size queries of that same CCCL (its include/cccl first, for that file
# alone), so a planned CUB temp block is the one LibTorch allocates (CUB tunes its tiles per release).
# (FB_TORCH_CCCL names it on a machine whose toolkit is not under /usr/local/cuda-X.Y)
set(FB_TORCH_CCCL "" CACHE PATH "The CCCL include directory of the CUDA toolkit LibTorch was built with")
if(FB_TORCH_CCCL)
    set(_fb_torch_cccl "${FB_TORCH_CCCL}")
elseif(_fb_torch_ver MATCHES "\\+cu([0-9]+)([0-9])$")
    set(_fb_torch_cccl "/usr/local/cuda-${CMAKE_MATCH_1}.${CMAKE_MATCH_2}/include/cccl")
endif()
if(NOT _fb_torch_cccl OR NOT EXISTS "${_fb_torch_cccl}/cub/version.cuh")
    message(FATAL_ERROR "libtorch ${_fb_torch_ver}: its CUDA toolkit's CCCL headers (${_fb_torch_cccl}) are "
                        "missing; install them alone with the header-only package cuda-cccl-X-Y of that "
                        "toolkit (NVIDIA's CUDA repo; LibTorch +cu132: dnf install cuda-cccl-13-2). "
                        "(FB_TORCH_CCCL, when set, must be a directory holding cub/version.cuh.)")
endif()
file(STRINGS "${_fb_torch_cccl}/cub/version.cuh" _fb_torch_cub REGEX "^#define CUB_VERSION [0-9]+")
string(REGEX REPLACE "^#define CUB_VERSION ([0-9]+).*" "\\1" _fb_torch_cub "${_fb_torch_cub}")
if(NOT _fb_torch_cub MATCHES "^[0-9]+$")
    message(FATAL_ERROR "No CUB_VERSION in ${_fb_torch_cccl}/cub/version.cuh")
endif()
message(STATUS "libtorch's CCCL: ${_fb_torch_cccl} (CUB ${_fb_torch_cub})")
# (the file static_asserts that this CUB, not the default toolkit's, is the one its include path found)
set_source_files_properties(src/torch_cub_sizes.cu PROPERTIES
    COMPILE_OPTIONS "-I${_fb_torch_cccl};-DFB_TORCH_CUB_VERSION=${_fb_torch_cub}")

# libtorch's libkineto.a (profiler) references libcupti. 2.11 bundled cupti
# in libtorch/lib with a hash suffix; 2.12 dropped the bundle and expects
# the system CUDA toolkit's cupti. Prefer system, fall back to bundled.
get_filename_component(_TORCH_LIB_DIR "${Torch_DIR}/../../../lib" ABSOLUTE)
file(GLOB _TORCH_CUPTI "${_TORCH_LIB_DIR}/libcupti*.so*")
if(_TORCH_CUPTI)
    list(GET _TORCH_CUPTI 0 TORCH_CUPTI_LIBRARY)
    message(STATUS "Using bundled CUPTI: ${TORCH_CUPTI_LIBRARY}")
else()
    find_library(TORCH_CUPTI_LIBRARY cupti
        PATHS /usr/local/cuda/targets/x86_64-linux/lib /usr/local/cuda/lib64
        NO_DEFAULT_PATH)
    if(NOT TORCH_CUPTI_LIBRARY)
        find_library(TORCH_CUPTI_LIBRARY cupti REQUIRED)
    endif()
    message(STATUS "Using system CUPTI: ${TORCH_CUPTI_LIBRARY}")
endif()

# libtorch 2.12 stopped bundling NVSHMEM. libtorch_nvshmem.so is still part
# of the distribution and is pulled in transitively by libtorch.so, so the
# final executable must be able to resolve its NEEDED libnvshmem_host.so.3.
# The Fedora libnvshmem3-cuda-13 package installs into a non-standard
# /usr/lib64/nvshmem/13, so add an explicit -L there for the link step and
# RPATH it into the daemon binary so we don't need LD_LIBRARY_PATH at run.
find_library(NVSHMEM_HOST_LIBRARY nvshmem_host
    PATHS /usr/lib64/nvshmem/13 /usr/lib/x86_64-linux-gnu/nvshmem/13
    NO_DEFAULT_PATH)
if(NOT NVSHMEM_HOST_LIBRARY)
    message(FATAL_ERROR
        "libnvshmem_host.so.3 not found. Install: sudo dnf install libnvshmem3-cuda-13")
endif()
get_filename_component(NVSHMEM_LIB_DIR "${NVSHMEM_HOST_LIBRARY}" DIRECTORY)
message(STATUS "NVSHMEM: ${NVSHMEM_HOST_LIBRARY}")

# foxburrow_torch — what linking libtorch takes here, for foxburrow_core and for a check built from its own
# sources (failure_check): libtorch and NVSHMEM, the rpath the transitive nvshmem load needs, fmt header-only.
add_library(foxburrow_torch INTERFACE)
target_link_libraries(foxburrow_torch INTERFACE ${TORCH_LIBRARIES} ${NVSHMEM_HOST_LIBRARY})
# libtorch_nvshmem.so is loaded transitively by libtorch.so and needs libnvshmem_host.so.3.
# --disable-new-dtags is critical: it emits DT_RPATH instead of DT_RUNPATH, and only DT_RPATH propagates to
# transitive sharedlib loads (our RUNPATH would resolve only DIRECT NEEDED entries).
target_link_options(foxburrow_torch INTERFACE "-Wl,-rpath,${NVSHMEM_LIB_DIR}" "-Wl,--disable-new-dtags")
# libtorch 2.13 bundles fmt v12 (header-only) under its include tree; the -isystem libtorch/include ordering
# makes those headers win over the system fmt v11 headers, so code compiles against fmt::v12 symbols while the
# system libfmt (v11) only provides fmt::v11: undefined reference to fmt::v12::vformat at link. Force fmt fully
# header-only so every symbol is defined inline from libtorch's bundled headers.
target_compile_definitions(foxburrow_torch INTERFACE FMT_HEADER_ONLY)

# fdk-aac — the AAC-LC encoder for video soundtracks (MiniMax-H3 generates audio
# jointly with video, so its MP4s need a real audio track). Runtime library only;
# the header comes from fdk-aac-free-devel.
find_library(FDK_AAC_LIBRARY NAMES fdk-aac)
if(NOT FDK_AAC_LIBRARY)
    message(FATAL_ERROR
        "libfdk-aac not found. Install: sudo dnf install fdk-aac-free fdk-aac-free-devel")
endif()
find_path(FDK_AAC_INCLUDE_DIR fdk-aac/aacenc_lib.h)
if(NOT FDK_AAC_INCLUDE_DIR)
    message(FATAL_ERROR
        "fdk-aac headers not found. Install: sudo dnf install fdk-aac-free-devel")
endif()
message(STATUS "fdk-aac: ${FDK_AAC_LIBRARY}")

find_package(Boost REQUIRED COMPONENTS system)
# spdlog is VENDORED, not taken from the distro. libtorch 2.13 bundles fmt v12
# and its -isystem include ordering makes those headers win over the system
# fmt (see FMT_HEADER_ONLY in foxburrow_torch above), so spdlog gets compiled against fmt v12 —
# and spdlog < 1.15 cannot: 1.14's common.h calls fmt::basic_format_string,
# which v12 moved, so it resolves to std::basic_format_string and the build
# dies in every TU. That is a property of the DISTRO, and our fleet spans
# three Fedora releases (41/42/44 => spdlog 1.14.1/1.15.3/1.15.3), so the same
# commit compiled on two boxes and not the third. Pinning one known-good
# spdlog here makes the build identical everywhere and independent of what the
# host happens to ship. Header-only + SPDLOG_FMT_EXTERNAL so it keeps using
# libtorch's bundled fmt rather than vendoring a second one.
include(FetchContent)
set(SPDLOG_FMT_EXTERNAL ON  CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_SHARED  OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_TESTS   OFF CACHE BOOL "" FORCE)
set(SPDLOG_INSTALL       OFF CACHE BOOL "" FORCE)
FetchContent_Declare(spdlog
    GIT_REPOSITORY https://github.com/gabime/spdlog.git
    GIT_TAG        v1.15.3
    GIT_SHALLOW    TRUE)
FetchContent_MakeAvailable(spdlog)
find_package(nlohmann_json REQUIRED)
find_package(Threads REQUIRED)
find_package(PNG REQUIRED)
# libjpeg (libjpeg-turbo): the vision encoder decodes JPEG exactly as PIL does
# (gemma4_vision.cpp). Fedora: sudo dnf install libjpeg-turbo-devel
find_package(JPEG REQUIRED)
find_package(OpenSSL REQUIRED)
# ICU: Unicode regex (\p{L}, lookahead) and NFC for the Qwen3 pre-tokenizer.
find_package(ICU REQUIRED COMPONENTS uc i18n)

# Override the system allocator with jemalloc. With 100+ threads (hashers,
# loaders, OpenMP) churning model-tensor allocations, glibc malloc's per-arena
# retention bloats RSS and is slow to return memory to the OS — on a shared,
# RAM-tight box that means swap/OOM. jemalloc keeps RSS lower under heavy
# threading and (with background_thread, see src/jemalloc_conf.cpp) purges back
# to the OS aggressively. Linked directly to the daemon so it interposes
# malloc/free process-wide — no LD_PRELOAD needed. We link the runtime soname
# directly so no -devel package is required (we don't call jemalloc APIs).
find_library(JEMALLOC_LIBRARY NAMES jemalloc)
if(NOT JEMALLOC_LIBRARY)
    find_file(JEMALLOC_LIBRARY NAMES libjemalloc.so.2 libjemalloc.so
              PATHS /usr/lib64 /lib64 /usr/lib /usr/local/lib REQUIRED)
endif()
message(STATUS "jemalloc: ${JEMALLOC_LIBRARY}")

# libtorch ships its own CUDA runtime (cudart, cublas, cudnn) in libtorch/lib.
# RPATH it in so we don't need LD_LIBRARY_PATH at runtime.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)

find_library(FOXBURROW_CUDNN_LIBRARY NAMES cudnn libcudnn.so.9
    HINTS "${_TORCH_LIB_DIR}" REQUIRED)
find_path(FOXBURROW_CUDNN_INCLUDE_DIR cudnn.h
    HINTS /usr/include /usr/local/cuda/include "${_fb_torch_root}/include" REQUIRED)

# Operator resource declarations depend on the installed native allocation
# layouts. A library upgrade requires reviewing those declarations together.
file(READ "${_fb_torch_root}/build-hash" FOXBURROW_TORCH_REVISION)
string(STRIP "${FOXBURROW_TORCH_REVISION}" FOXBURROW_TORCH_REVISION)
if(NOT FOXBURROW_TORCH_REVISION STREQUAL "cf30153c4c131c8164ee7798e5022d810682e2cb")
    message(FATAL_ERROR "libtorch allocation-layout revision is not reviewed: ${FOXBURROW_TORCH_REVISION}")
endif()
include(FetchContent)
FetchContent_Declare(cutlass_attention
    URL https://github.com/NVIDIA/cutlass/archive/da5e086dab31d63815acafdac9a9c5893b1c69e2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR include)
FetchContent_MakeAvailable(cutlass_attention)

# xgrammar (Apache-2.0) constrains the LLM's decoding to a JSON schema
# (LLM_DESIGN §5.6). Fetched at a pinned release like spdlog and CUTLASS. Its
# own CMakeLists forces -Werror and -flto on whatever compiler it meets, so
# only the sources are fetched (SOURCE_SUBDIR names a directory without one)
# and its C++ core is built here as an ordinary static library. It is fetched
# code, so it is exempt from the warnings-as-errors contract like CUTLASS.
FetchContent_Declare(xgrammar
    GIT_REPOSITORY https://github.com/mlc-ai/xgrammar.git
    # On the next release (with upstream PR #980: jump-forward stops at token
    # alternatives), delete Engine::forced_length and use the matcher's own
    # jump-forward tokens (gemma4_engine.cpp, REVISIT; owner 2026-10-28).
    GIT_TAG        v0.2.8
    GIT_SHALLOW    TRUE
    GIT_SUBMODULES 3rdparty/dlpack
    SOURCE_SUBDIR  include)
FetchContent_MakeAvailable(xgrammar)
file(GLOB_RECURSE _fb_xgrammar_sources CONFIGURE_DEPENDS "${xgrammar_SOURCE_DIR}/cpp/*.cc")
list(FILTER _fb_xgrammar_sources EXCLUDE REGEX "/cpp/tvm_ffi/.*\\.cc$")
add_library(foxburrow_xgrammar STATIC ${_fb_xgrammar_sources})
target_include_directories(foxburrow_xgrammar SYSTEM PUBLIC
    "${xgrammar_SOURCE_DIR}/include"
    "${xgrammar_SOURCE_DIR}/3rdparty/picojson"
    "${xgrammar_SOURCE_DIR}/3rdparty/dlpack/include")
target_compile_definitions(foxburrow_xgrammar PUBLIC
    XGRAMMAR_ENABLE_CPPTRACE=0 XGRAMMAR_ENABLE_INTERNAL_CHECK=0)
# The directory's options are cmake/Warnings.cmake's warning set and the
# Release debug flags above; the warnings go, the debug flags stay so crash
# backtraces through xgrammar keep their frames and lines.
set_target_properties(foxburrow_xgrammar PROPERTIES
    COMPILE_OPTIONS ""
    COMPILE_WARNING_AS_ERROR OFF
    CXX_STANDARD 17
    POSITION_INDEPENDENT_CODE ON)
target_compile_options(foxburrow_xgrammar PRIVATE
    $<$<CONFIG:Release>:-g1> $<$<CONFIG:Release>:-fno-omit-frame-pointer>)

add_library(foxburrow_core STATIC
    src/checksum.cpp
    src/content_digest.cpp
    src/prepared_sdxl_model.cpp
    src/clip_g.cpp
    src/clip_l.cpp
    src/sdxl_component_owner.cpp
    src/cost_model.cpp
    src/stage_resource_plan.cpp
    src/plan_expr.cpp
    src/plan_dim.cpp
    src/plan_trace.cpp
    src/plan_rules.cpp
    src/plan_operator.cpp
    src/plan_template.cpp
    src/plan_offsets.cpp
    src/plan_store.cpp
    src/plan_cache.cpp
    src/plan_access.cpp
    src/image_family_resource_plan.cpp
    src/bgremover_resource_plan.cpp
    src/attention_plan.cpp
    src/attention_kernel_plan.cu
    src/convolution_plan.cpp
    src/kernel_tuning.cpp
    src/measurement_table.cpp
    src/sdxl_resource_plan.cpp
    src/pixel_ceiling.cpp
    src/prompt_embeddings.cpp
    src/demand_tracker.cpp
    src/dit_common.cpp
    src/dispatcher.cpp
    src/dtype.cpp
    src/esrgan_common.cpp
    src/event_bus.cpp
    src/content_key.cpp
    src/family_traits.cpp
    src/gpu.cpp
    src/torch.cpp
    src/cpu_meter.cpp
    src/gpu_class.cpp
    src/lane.cpp
    src/gpus.cpp
    src/model.cpp
    src/model_base.cpp
    src/model_cache.cpp
    src/model_loader.cpp
    src/host_warmer.cpp
    src/model_type.cpp
    src/numa.cpp
    src/gpu_runner.cpp
    src/job.cpp
    src/job_wait_clock.cpp
    src/stage_decomposer.cpp
    src/stage_decomposers.cpp
    src/scheduler.cpp
    src/scheduler_driver.cpp
    src/dit_fit_record.cpp
    src/stage_dag.cpp
    src/stage_failure.cpp
    src/work_queue.cpp
    src/fp8_calib_cache.cpp
    src/fp_cache.cpp
    src/http_server.cpp
    src/lora.cpp
    src/lora_master.cpp
    src/model_registry.cpp
    src/bundle_resolve.cpp
    src/ready_inventory.cpp
    src/noise_blend.cpp
    src/reduction_plan.cu
    src/torch_cub_sizes.cu
    src/flow_match_sampler.cpp
    src/flux_vae.cpp
    src/pipeline.cpp
    src/birefnet.cpp
    src/birefnet_deform.cpp
    src/birefnet_swin.cpp
    src/bgremover_kind.cpp
    src/embedder_kind.cpp
    src/text_embedder.cpp
    src/embed_local.cpp
    src/image_ops.cpp
    src/pixel_encoding.cpp
    src/inpaint_common.cpp
    src/fbcache.cpp
    src/runtime_tuning.cpp
    src/fused_norm.cu
    src/anima_fused.cu
    src/moss_kernels.cu
    src/group_norm_nhwc.cu
    src/fp8_quant.cu
    src/sdxl_fp8_gemm.cu
    src/nvfp4_quant.cu
    src/rgb_to_nv12.cu
    src/sage/fused/fused.cu
    src/sage/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.cu
    src/sage/qattn/sm89_vdn_window_attn.cu
    src/sage/qattn/sm89_veda_attn.cu
    src/sage/sage_attention.cu
    src/flux2_dit.cpp
    src/flux2_vae.cpp
    src/flux2_pipeline.cpp
    src/progress.cpp
    src/sdxl_helpers.cpp
    src/stage.cpp
    src/stage_op.cpp
    src/tensor_transfer.cpp
    src/traffic_stats.cpp
    src/upscale_op.cpp
    src/sdxl_components.cpp
    src/vae_kind.cpp
    src/cuda_arena.cpp
    src/vmm_driver.cpp
    src/vmm_space.cpp
    src/host_monitor.cpp
    src/ledger.cpp
    src/header_cache.cpp
    src/pixel_profiles.cpp
    src/profile_store.cpp
    src/reservation.cpp
    src/residency.cpp
    src/stage_profiler.cpp
    src/cuda_allocator.cpp
    src/size_class.cpp
    src/resident_layout.cpp
    src/config.cpp
    src/card_lock.cpp
    src/config_runtime.cpp
    src/png_writer.cpp
    src/pth_loader.cpp
    src/qwen3_encoder.cpp
    src/qwen3_geometry.cpp
    src/diffusion_text_model.cpp
    src/ltx_pixel_norm.cu
    src/ltx_vae_resource_plan.cpp
    src/ltx_resource_plan.cpp
    src/sage_resource_plan.cpp
    src/realesrgan.cpp
    src/regional.cpp
    src/qwen3_tokenizer.cpp
    src/t5_tokenizer.cpp
    src/cosmos_dit.cpp
    src/qwenimage_vae.cpp
    src/anima_pipeline.cpp
    src/moss_dit.cpp
    src/moss_pipeline.cpp
    src/qwen35_encoder.cpp
    src/s3_dit.cpp
    src/safetensors.cpp
    src/file_publish.cpp
    src/log_sink.cpp
    src/lora_structure.cpp
    src/failure.cpp
    src/safetensors_writer.cpp
    src/fp8_weight_cache.cpp
    src/weight_disk_cache.cpp
    src/sdxl_host_recipe.cpp
    src/sdxl_checkpoint_loader.cpp
    src/io_meter.cpp
    src/weights.cpp
    src/pinned_staging.cpp
    src/sdxl_host_blocks.cpp
    src/host_block_source.cpp
    src/block_prefetcher.cpp
    src/fp8_native.cpp
    src/meta_operator_plan.cpp
    src/sampler.cpp
    src/comfy_quant.cpp
    src/brownian_tree.cpp
    src/image_io.cpp
    src/image_preparation.cpp
    src/anima_image.cpp
    src/host_tensor_allocation.cpp
    src/stage_output_fingerprint.cpp
    src/jtp3.cpp
    src/hydra35.cpp
    src/state_dict_loader.cpp
    src/tagger.cpp
    src/tagger_kind.cpp
    src/tiled_vae.cpp
    src/tokenization.cpp
    src/train_adapter.cpp
    src/train_adapter_gemm.cu
    src/train_autograd.cpp
    src/train_dataset.cpp
    src/train_loss.cu
    src/train_optimizer.cpp
    src/train_optimizer.cu
    src/train_stages.cpp
    src/train_state.cpp
    src/unet.cpp
    src/upscaler_kind.cpp
    src/vae.cpp
    src/gemma3_tokenizer.cpp
    src/gemma3_encoder.cpp
    src/gemma4_tokenizer.cpp
    src/gemma4_chat.cpp
    src/gemma4_model.cpp
    src/gemma4_kv.cpp
    src/gemma4_kv_host.cpp
    src/gemma4_attention.cu
    src/gemma4_gemv.cu
    src/gemma4_fused.cu
    src/gemma4_sample.cu
    src/gemma4_grammar.cpp
    src/gemma4_vision.cpp
    src/gemma4_engine.cpp
    src/llm_service.cpp
    src/llm_http.cpp
    src/ltx_text.cpp
    src/ltx_tae.cpp
    src/ltx_vae.cpp
    src/ltx_dit.cpp
    src/cuda_graph_session.cpp
    src/minimax_h3_dit.cpp
    src/h3_attn_profile.cpp
    src/h3_vdn.cpp
    src/h3_vdn_kernels.cu
    src/h3_veda.cpp
    src/h3_veda_plan.cpp
    src/h3_latent_upscaler.cpp
    src/ltx_latent_upsampler.cpp
    src/minimax_h3_vae.cpp
    src/nvfp4_w4a16.cu
    src/int8_convrot.cu
    src/minimax_h3_audio_vae.cpp
    src/minimax_h3_text.cpp
    src/minimax_h3_pipeline.cpp
    src/h3_resource_plan.cpp
    src/ltx_pipeline.cpp
    src/shared_module_guard.cpp
    src/nvfp4.cpp
    src/nvfp4_native.cpp
    src/native_kernel_residency.cpp
    src/video_encoder.cpp
    src/vae_tile_selector.cpp
    src/zimage_pipeline.cpp
)
target_include_directories(foxburrow_core PUBLIC include)
# third_party as SYSTEM. Restored after ecec347 removed it.
#
# The intent behind removing it -- diagnostics fixed where they originate, not
# silenced -- is right for code we author, and every one of our own sources
# still compiles under -Werror. It cannot hold for minimp4 and stb_image:
# they are upstream drops, and "correcting" them means carrying a private fork
# of somebody else's file that every future update has to re-apply.
#
# The decisive case is CUTLASS, which is not even in the tree: it is FETCHED at
# configure time into build/_deps, so there is no file to correct. Under the
# strict contract its headers fail the build with "implicit by-copy capture of
# this is deprecated" and nothing in this repository can fix that.
target_include_directories(foxburrow_core PRIVATE ${FDK_AAC_INCLUDE_DIR})
target_include_directories(foxburrow_core PRIVATE ${FOXBURROW_CUDNN_INCLUDE_DIR})
target_include_directories(foxburrow_core SYSTEM PRIVATE third_party)
set_property(SOURCE src/attention_kernel_plan.cu APPEND PROPERTY
    INCLUDE_DIRECTORIES "${cutlass_attention_SOURCE_DIR}/include")
target_link_libraries(foxburrow_core PUBLIC
    foxburrow_torch
    ${FOXBURROW_CUDNN_LIBRARY}
    ${TORCH_CUPTI_LIBRARY}
    Boost::system
    nlohmann_json::nlohmann_json
    OpenSSL::Crypto
    foxburrow_xgrammar
    JPEG::JPEG
    PNG::PNG
    ICU::uc
    ICU::i18n
    ${FDK_AAC_LIBRARY}
    spdlog::spdlog_header_only
    # NVML — thermal/power throttle probe. Linked dynamically because
    # libnvidia-ml.so ships with the driver, not CUDA. Optional via
    # dlopen-fallback inside Gpu::start_nvml_probe, but the simplest
    # path is just to link.
    nvidia-ml
)

# ── foxburrowd — the ONLY executable ────────────────────────────────────────
# The test_*/smoke/inspect/bw_bench targets were removed: they had rotted against
# the current APIs (stale PinnedSlotPool ctor, removed foxburrow::generate, changed
# init_global_pinned_pools arity) and broke `cmake --build build` for everyone.
add_executable(foxburrowd src/main.cpp src/jemalloc_conf.cpp)

# Universal-retry tripwire (RT-3): retriable() defaults TRUE on the promise
# that every stage consumes bus inputs through take_or_cached only. That
# promise is enforced at build time — a direct bus.take() in a run body
# fails the foxburrowd build, matching what stage.hpp's comment claims.
add_custom_command(TARGET foxburrowd POST_BUILD
    COMMAND bash ${CMAKE_SOURCE_DIR}/tools/testset/check_no_bus_take.sh
    COMMENT "tripwire: no direct bus.take in stage run bodies"
    VERBATIM)

# S1 tripwire (docs/plans/design-unified-plan-system-2026-12-16.md §4, §11): traced model code reads tensor
# sizes only through fb:: (plan_access.hpp). Switched on for a family's sources as the family moves onto Dim;
# every source is checked on its own (a stamp per file), and any plain size read fails the build. CUDA
# sources are checked as their host code (--cuda-host-only, with the toolkit that compiles them), and a source
# that does not parse fails the check rather than passing it with no matches.
set(FB_PLAN_CHECKED_SOURCES
    src/minimax_h3_dit.cpp
    src/nvfp4_w4a16.cu
    src/group_norm_nhwc.cu
    src/fused_norm.cu
    src/fp8_quant.cu
    src/int8_convrot.cu
    src/anima_fused.cu
    src/h3_vdn_kernels.cu
    src/moss_kernels.cu
    src/nvfp4_quant.cu
    src/reduction_plan.cu
    src/ltx_pixel_norm.cu
    src/brownian_tree.cpp
    src/tagger.cpp
    src/jtp3.cpp
    src/hydra35.cpp
    src/dit_common.cpp
    src/clip_l.cpp
    src/clip_g.cpp
    src/minimax_h3_pipeline.cpp
    src/minimax_h3_audio_vae.cpp
    src/minimax_h3_vae.cpp
    src/h3_latent_upscaler.cpp
    src/minimax_h3_text.cpp
    src/qwen3_encoder.cpp
    src/unet.cpp
    src/sdxl_components.cpp
    src/pipeline.cpp
    src/sampler.cpp
    src/sdxl_helpers.cpp
    src/tiled_vae.cpp
    src/vae.cpp
    src/ltx_vae.cpp
    src/ltx_dit.cpp
    src/ltx_pipeline.cpp
    src/ltx_latent_upsampler.cpp
    src/fbcache.cpp
    src/ltx_text.cpp
    src/gemma3_encoder.cpp
    src/flux2_vae.cpp
    src/moss_dit.cpp
    src/qwen35_encoder.cpp
    src/moss_pipeline.cpp
    src/cosmos_dit.cpp
    src/qwenimage_vae.cpp
    src/anima_pipeline.cpp
    src/realesrgan.cpp
    src/upscaler_kind.cpp
    src/esrgan_common.cpp
    src/pixel_encoding.cpp
    src/inpaint_common.cpp
    src/regional.cpp
    src/h3_veda_plan.cpp
    src/h3_vdn.cpp
)
# Headers whose inline code is on the traced path, checked through every checked source that includes them
# (their paths, as a regex, for clang-query's isExpansionInFileMatching; a dependency of every stamp).
set(FB_PLAN_CHECKED_HEADERS
    include/foxburrow/no_init_layers.hpp
    include/foxburrow/video_frames.hpp
    include/foxburrow/row_streaming.hpp
)
# AUTO: runs where clang-query is installed, warns where it is not. ON: a host without it fails to configure
# (the dev host's builds set ON, so the check can never be silently off there).
set(FB_PLAN_SIZE_CHECK AUTO CACHE STRING "S1 plan size check: ON, OFF or AUTO")
set_property(CACHE FB_PLAN_SIZE_CHECK PROPERTY STRINGS ON OFF AUTO)
string(TOUPPER "${FB_PLAN_SIZE_CHECK}" FB_PLAN_SIZE_CHECK)
if(NOT FB_PLAN_SIZE_CHECK MATCHES "^(ON|OFF|AUTO)$")
    message(FATAL_ERROR "FB_PLAN_SIZE_CHECK must be ON, OFF or AUTO, not '${FB_PLAN_SIZE_CHECK}'")
endif()
find_program(FB_CLANG_QUERY clang-query)
if(FB_PLAN_SIZE_CHECK STREQUAL "ON" AND NOT FB_CLANG_QUERY)
    message(FATAL_ERROR "FB_PLAN_SIZE_CHECK=ON but clang-query is not installed (clang-tools-extra)")
endif()
if(FB_CLANG_QUERY AND NOT FB_PLAN_SIZE_CHECK STREQUAL "OFF")
    set(_fb_plan_stamps "")
    set(_fb_header_paths "")
    foreach(_fb_header ${FB_PLAN_CHECKED_HEADERS})
        list(APPEND _fb_header_paths ${CMAKE_SOURCE_DIR}/${_fb_header})
    endforeach()
    # (every regex metacharacter a path may hold, escaped)
    set(_fb_header_regex "${FB_PLAN_CHECKED_HEADERS}")
    # (the backslash first: the escapes the loop adds are not escaped again)
    string(REPLACE "\\" "\\\\" _fb_header_regex "${_fb_header_regex}")
    foreach(_fb_meta . + * ? ^ $ "(" ")" "[" "]" "{" "}" "|")
        string(REPLACE "${_fb_meta}" "\\${_fb_meta}" _fb_header_regex "${_fb_header_regex}")
    endforeach()
    string(REPLACE ";" "|" _fb_header_regex "${_fb_header_regex}")
    # (the toolkit that compiles the CUDA sources: their host code is checked with it)
    get_filename_component(_fb_cuda_root "${CMAKE_CUDA_COMPILER}" REALPATH)
    get_filename_component(_fb_cuda_root "${_fb_cuda_root}" DIRECTORY)
    get_filename_component(_fb_cuda_root "${_fb_cuda_root}" DIRECTORY)
    foreach(_fb_source ${FB_PLAN_CHECKED_SOURCES})
        string(REPLACE "/" "_" _fb_name ${_fb_source})
        set(_fb_stamp ${CMAKE_BINARY_DIR}/plan_size_check/${_fb_name}.stamp)
        add_custom_command(OUTPUT ${_fb_stamp}
            COMMAND ${CMAKE_COMMAND} -E env "FB_CUDA_ROOT=${_fb_cuda_root}"
                    bash ${CMAKE_SOURCE_DIR}/tools/plan_size_check/check_size_reads.sh
                    ${CMAKE_BINARY_DIR} ${CMAKE_SOURCE_DIR}/tools/plan_size_check/size_reads.query
                    ${CMAKE_SOURCE_DIR}/${_fb_source} "${_fb_header_regex}"
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/plan_size_check
            COMMAND ${CMAKE_COMMAND} -E touch ${_fb_stamp}
            DEPENDS ${CMAKE_SOURCE_DIR}/${_fb_source}
                    ${CMAKE_SOURCE_DIR}/tools/plan_size_check/size_reads.query
                    ${CMAKE_SOURCE_DIR}/tools/plan_size_check/check_size_reads.sh
                    ${_fb_header_paths}
            COMMENT "plan size check (S1): ${_fb_source}"
            VERBATIM)
        list(APPEND _fb_plan_stamps ${_fb_stamp})
    endforeach()
    add_custom_target(plan_size_check ALL DEPENDS ${_fb_plan_stamps})
elseif(NOT FB_PLAN_SIZE_CHECK STREQUAL "OFF")
    message(WARNING "clang-query not found: the plan size check (S1) does not run on this host "
                    "(-DFB_PLAN_SIZE_CHECK=ON makes that an error)")
endif()

# Export the dynamic symbol table so the std::set_terminate handler's
# backtrace_symbols_fd() prints FUNCTION NAMES rather than bare addresses.
# Without this the handler still fires and still says whether an exception was
# active, but the stack is unresolvable — which is most of what made the
# recurring prod SIGABRT undiagnosable in the first place. Costs nothing at
# runtime; only makes the symbol table visible to the dynamic linker.
target_link_options(foxburrowd PRIVATE -rdynamic)
target_link_libraries(foxburrowd PRIVATE
    ${JEMALLOC_LIBRARY}   # FIRST so its malloc/free interpose over libc's
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# Host-only configuration regression checks use the same parser as the daemon.
add_executable(config_check tests/config_check.cpp src/config.cpp src/file_publish.cpp src/stage_op.cpp)
target_include_directories(config_check PRIVATE include)
target_link_libraries(config_check PRIVATE spdlog::spdlog_header_only nlohmann_json::nlohmann_json)

# log_sink_check — the log's rotation (plan 8.4 T2, T4): footers, headers, and raw stderr following each
# rotation, on a temporary directory. Host-only, seconds; in the default target so it cannot rot.
add_executable(log_sink_check tests/log_sink_check.cpp src/log_sink.cpp src/config.cpp src/file_publish.cpp
               src/stage_op.cpp)
target_include_directories(log_sink_check PRIVATE include)
target_link_libraries(log_sink_check PRIVATE spdlog::spdlog_header_only nlohmann_json::nlohmann_json)

# failure_check — the error model (plan DESIGN 9.2 §1): the reason table against the wire classes the bot has
# always been sent, the classifier by type for every branch, only OOM reasons take the ladder. Host-only, under
# a second; in the default target so it cannot rot.
# (Its own sources only, not foxburrow_core: the error model is checked without rebuilding the engine.)
add_executable(failure_check tests/failure_check.cpp src/failure.cpp src/vmm_driver.cpp)
target_include_directories(failure_check PRIVATE include)
target_include_directories(failure_check SYSTEM PRIVATE third_party)
target_link_libraries(failure_check PRIVATE
    foxburrow_torch
    CUDA::cudart
    spdlog::spdlog_header_only
    ${CMAKE_DL_LIBS}
    Threads::Threads
)

# lora_structure_check — the uploaded-LoRA structure check (adapter_structure_error) against the verdicts of the
# bot validator it was ported from (plan 8.5 R2). Host-only, seconds; in the default target so it cannot rot.
add_executable(lora_structure_check tests/lora_structure_check.cpp)
target_link_libraries(lora_structure_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# layout_check — step-1 acceptance for the weight-slot layout table. READ-ONLY:
# walks module skeletons, opens no file, creates no CUDA context, runs no
# generation. Built as part of the default target ON PURPOSE, so it cannot rot
# silently the way the old test_* targets did.
add_executable(layout_check tools/layout_check.cpp)
target_link_libraries(layout_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# hole_evict_check retired with plan_hole_evictions (WORKING_PLAN 2.11.a).

# vmm_check — acceptance suite for the VMM arena (WORKING_PLAN.txt section 6).
# Case 0 is the Phase 0 go/no-go gate. Host-compiled (no kernels, no libtorch):
# runtime API + the dlsym-bound driver table, so it runs against the bare stack.
add_executable(vmm_check tools/vmm_check.cpp src/vmm_driver.cpp src/vmm_space.cpp src/card_lock.cpp src/file_publish.cpp)
target_include_directories(vmm_check PRIVATE include)
target_link_libraries(vmm_check PRIVATE CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS} spdlog::spdlog_header_only)

add_executable(model_ownership_check EXCLUDE_FROM_ALL tests/model_ownership_check.cpp)
target_link_libraries(model_ownership_check PRIVATE foxburrow_core Threads::Threads)

# vdn_bench — micro-benchmark for the VDN hybrid attention branch (h3_vdn.hpp):
# per-section CUDA-event timing of one block against the dense attention it
# replaces, on synthetic tensors. Needs a GPU; not part of `all`.
add_executable(vdn_bench EXCLUDE_FROM_ALL tools/vdn_bench.cpp)
target_link_libraries(vdn_bench PRIVATE foxburrow_core spdlog::spdlog_header_only Threads::Threads)

# veda_bench — correctness check and micro-benchmark for Veda sparse attention
# (h3_veda.hpp): the block-sparse kernel against exact fp32 attention, and one
# Veda attention per DiT block against the dense kernels, on synthetic tensors.
# Reaches the sage quantisers and the dense kernel launcher directly (this tool
# has no stage plan), hence src/sage. Needs a GPU; not part of `all`.
add_executable(veda_bench EXCLUDE_FROM_ALL tools/veda_bench.cpp)
target_include_directories(veda_bench PRIVATE src/sage)
target_link_libraries(veda_bench PRIVATE foxburrow_core spdlog::spdlog_header_only Threads::Threads)

# st_roundtrip — acceptance for the safetensors writer, read back through the
# tree's own reader. HOST-ONLY, default target, same reasoning as layout_check.
add_executable(st_roundtrip tools/st_roundtrip.cpp)
target_link_libraries(st_roundtrip PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# moss_int8_layout — restores a MOSS-Image INT8 file from the retired transposed
# weight layout to the published [N, K] the engine reads, once, offline (the
# engine refuses a file still in the retired layout).
add_executable(moss_int8_layout tools/moss_int8_layout.cpp)
target_link_libraries(moss_int8_layout PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# flux2_vae_stream_check — the streamed FLUX.2 VAE (MOSS) against the plain
# whole-picture one and the tiled one: PSNR, replay and measured peaks, PNGs.
# Takes the VAE file and a picture, so it is not a default target.
add_executable(flux2_vae_stream_check EXCLUDE_FROM_ALL tools/flux2_vae_stream_check.cpp)
target_link_libraries(flux2_vae_stream_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# st_read_check — the parallel cold-read must be byte-identical to a plain
# read. Compares every tensor against a single-pread ground truth at several
# (threads, chunk) settings. Takes a real model path, so it is not a default
# target; run it against a checkpoint after touching the read path.
add_executable(st_read_check EXCLUDE_FROM_ALL tools/st_read_check.cpp)
target_link_libraries(st_read_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# h3_upscaler_check — the H3 clean-latent 2x upscaler compared with the
# reference PyTorch model's outputs written by
# tools/testset/h3_upscaler_cases.py, on the CPU and traced on Meta. Host-only.
add_executable(h3_upscaler_check EXCLUDE_FROM_ALL tools/h3_upscaler_check.cpp)
target_link_libraries(h3_upscaler_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# ltx_upsampler_check — the LTX 2x spatial latent upsampler compared with the
# reference PyTorch model's outputs written by
# tools/testset/ltx_upsampler_cases.py. Host-only.
add_executable(ltx_upsampler_check EXCLUDE_FROM_ALL tools/ltx_upsampler_check.cpp)
target_link_libraries(ltx_upsampler_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# lora_classify — what the registry's classifier makes of safetensors headers
# (files, or a stream of headers from another host), with no daemon. Run over a
# library before a burrow takes a classifier change. Host-only.
add_executable(lora_classify EXCLUDE_FROM_ALL tools/lora_classify.cpp)
target_link_libraries(lora_classify PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# lycoris_check — every LoRA adapter type (LoRA/LoCon/Tucker, LoHa, LoKr,
# GLoRA, OFT, BOFT, IA3, full/diff, DoRA on each) reconstructed by the shared
# reconstruct_lora path and compared with an independent float64 reference
# written by tools/testset/lycoris_cases.py. Host-only.
add_executable(lycoris_check EXCLUDE_FROM_ALL tools/lycoris_check.cpp)
target_link_libraries(lycoris_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# train_optim_check — the training optimizers (AdamW, schedule-free AdamW,
# Prodigy) stepped on the CPU on a small quadratic; its output is compared with
# float64 references by tools/train/optim_reference.py. Host-only.
add_executable(train_optim_check EXCLUDE_FROM_ALL tools/train_optim_check.cpp)
target_link_libraries(train_optim_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# train_caption_check — the caption variants a training job caches, with and
# without Anima's section order, and that order's promise checked. Host-only.
add_executable(train_caption_check EXCLUDE_FROM_ALL tools/train_caption_check.cpp)
target_link_libraries(train_caption_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# train_bucket_check — a training dataset's buckets and schedule at one and at
# several resolutions (multi-resolution training). Host-only.
add_executable(train_bucket_check EXCLUDE_FROM_ALL tools/train_bucket_check.cpp)
target_link_libraries(train_bucket_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# train_layout_check — the adapter layout of a training request on stand-in
# modules: names, places and shapes, and that the text-encoder target only
# appends. Host-only.
add_executable(train_layout_check EXCLUDE_FROM_ALL tools/train_layout_check.cpp)
target_link_libraries(train_layout_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# train_dropout_check — rank and module dropout of low-rank adapters: the
# draws, the bound tensors and the gradients against autograd. Host-only.
add_executable(train_dropout_check EXCLUDE_FROM_ALL tools/train_dropout_check.cpp)
target_link_libraries(train_dropout_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# train_graph_cycle_check — a graph of recorded operators is freed when it is
# dropped without its backward (a step that failed in its forward). Host-only.
add_executable(train_graph_cycle_check EXCLUDE_FROM_ALL tools/train_graph_cycle_check.cpp)
target_link_libraries(train_graph_cycle_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# train_adapter_check — the recorded adapter operators (LoRA, LoHa, LoKr, DoRA,
# LoCon) against autograd over the expressions they replace. Host-only.
add_executable(train_adapter_check EXCLUDE_FROM_ALL tools/train_adapter_check.cpp)
target_link_libraries(train_adapter_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# ledger_check — acceptance for the Ledger core (redesign P1). HOST-ONLY: the
# core is pure address arithmetic, no CUDA context, no files. Default target
# for the same reason as layout_check: a test that must be asked for is a test
# that rots.
add_executable(ledger_check tools/ledger_check.cpp src/ledger.cpp src/reservation.cpp src/profile_store.cpp)
target_include_directories(ledger_check PRIVATE include)

# replay_harness — §10's replay verification core. HOST-ONLY: prod-shaped
# stage traces (files or the built-in synthetic mixes) replay against the
# REAL ReservationBook + Ledger under a simulated clock; every §6/§7
# incident is a named regression. Default target so it cannot rot.
add_executable(replay_harness tools/replay_harness.cpp src/ledger.cpp src/reservation.cpp)
target_include_directories(replay_harness PRIVATE include)

# fp8_scale_check — the per-output-channel fp8 weight scale must (a) reconstruct
# the bf16 GEMM to within fp8's own error and (b) actually beat the per-tensor
# scale on outlier-rowed weights, which is the only reason it exists. Needs a
# CUDA device with fp8 tensor cores; exits 77 when there is none.
add_executable(fp8_scale_check tools/fp8_scale_check.cpp)
target_link_libraries(fp8_scale_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# fp8_host_quant_check — the fused host quantise behind every promoted SDXL
# UNet must give the same bytes as the torch expression it replaced. HOST-ONLY
# (torch, no CUDA device); non-zero exit on any difference.
add_executable(fp8_host_quant_check tools/fp8_host_quant_check.cpp)
target_link_libraries(fp8_host_quant_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# sdxl_conv_fp8_check — [sdxl] fp8_conv's GroupNorm+SiLU e4m3 output (bit-exact
# against the fp16 path) and FP8 convolution (against fp32 conv2d) on a CUDA card
# with e4m3 tensor cores. A guard: non-zero exit on failure.
add_executable(sdxl_conv_fp8_check tools/sdxl_conv_fp8_check.cpp)
target_link_libraries(sdxl_conv_fp8_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# nvfp4_sdxl_probe — exploratory, not a guard: what NVFP4 would do for SDXL's
# shapes on this card. Always exits 0; fp8_scale_check is the gate.
add_executable(nvfp4_sdxl_probe tools/nvfp4_sdxl_probe.cpp)
target_link_libraries(nvfp4_sdxl_probe PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# fp8_layout_check — a module's layout must be sized by the dtype its tensors
# ACTUALLY are. HOST-ONLY (torch, no CUDA device needed), and a real guard:
# non-zero exit on failure. Guards the bug where Float8 counted as a floating
# type and an fp8 module was measured at the inference dtype's 2 bytes, so a
# 3204.9 MiB fp8 UNet carved a 4898 MiB slot and fp8 bought no residency.
add_executable(fp8_layout_check tools/fp8_layout_check.cpp)
target_link_libraries(fp8_layout_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# ws_probe — is the working-set data the admission gate could read actually
# real? HOST-ONLY (no CUDA, no torch): loads data/profiles and prints the
# measured p95s beside the hardcoded default_family_ws. Exploratory, exits 0.
# Written because the journal's own fields disagree: six of the seven
# per-stage measurement fields are zero in 100% of rows (the Tracer that fills
# them is disabled unconditionally in main.cpp), and the one field that IS
# populated sums weights AND workspace, so it reads as device occupancy — a
# 15403 MiB p95 for sdxl_text_encode, and bigger geometries reporting smaller
# peaks. Anything that "just uses the measured number" must run this first.
add_executable(ws_probe tools/ws_probe.cpp src/profile_store.cpp)
target_include_directories(ws_probe PRIVATE include)

# convrot_check — the int8-ConvRot row quantiser's two kernels (whole-row smem
# fast path vs the grouped large-K path) must be byte-identical, and both must
# match a scalar reference. Needs a CUDA device; links the core like layout_check.
add_executable(convrot_check tools/convrot_check.cpp)
target_link_libraries(convrot_check PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

# int8_gemm_bench -- the INT8 ConvRot linear end to end on one card: cuBLASLt's s8 GEMM plus
# the rescale pass against the hand-written s8 kernel, on a list of shapes.
add_executable(int8_gemm_bench tools/int8_gemm_bench.cpp)
target_link_libraries(int8_gemm_bench PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)


# SageAttention3 (see src/sage/sage3/CMakeLists.txt for why it is its own
# target: compute_120a). Objects are linked into the daemon; the driver
# library provides cuTensorMapEncodeTiled for the TMA descriptors.
add_subdirectory(src/sage/sage3)
target_sources(foxburrow_core PRIVATE $<TARGET_OBJECTS:foxburrow_sage3>)
if(CMAKE_GENERATOR MATCHES "Ninja")
    # Missing depfiles otherwise let old CUDA objects survive public header
    # changes and read/write the wrong fields in shared C++ resource plans.
    # Run after every core build, including incremental builds with no relink.
    add_custom_target(cuda_dependency_check
        COMMAND "${CMAKE_COMMAND}" "-DNINJA=${CMAKE_MAKE_PROGRAM}"
            "-DBUILD_DIR=${CMAKE_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_cuda_dependencies.cmake"
        DEPENDS foxburrow_core
        COMMENT "Checking CUDA header dependency records")
    add_dependencies(foxburrowd cuda_dependency_check)
endif()
target_link_libraries(foxburrow_core PUBLIC cuda)
# cuBLAS directly (h3_vdn_kernels.cu: bf16-in/fp32-out batched GEMM through
# cublasGemmStridedBatchedEx on the ATen handle). Same library libtorch_cuda
# already loads at runtime; linking it explicitly resolves our own symbols.
target_link_libraries(foxburrow_core PUBLIC CUDA::cublas)
# cuBLASLt directly (kernel_tuning.cpp: measured matmul configurations through
# cublasLtMatmul on the ATen Lt handle). Also already loaded by libtorch_cuda.
target_link_libraries(foxburrow_core PUBLIC CUDA::cublasLt)

# ---------------------------------------------------------------------------
# INSTALL — a self-contained tree under /usr/foxburrow, so a burrow no longer
# depends on anyone's home directory.
#
#   cmake --build build -j<n>
#   sudo cmake --install build            (prefix defaults to /usr/foxburrow)
#
# Layout:
#   bin/     foxburrowd + the acceptance/diagnostic tools
#   lib64/   the libtorch shared objects the daemon links against
#   conf/    settings.ini.example ONLY — never the live settings.ini
#   assets/  the tokenizer files used by the configured model families
#   data/    profile journal the daemon writes at runtime (created empty)
#   logs/    daemon log destination (created empty)
#
# WHY THE LIBRARIES COME TOO. The build links libtorch out of a home directory.
# Installing binaries without those .so files would leave an installed tree that
# still cannot run without the home directory it was meant to replace, so the
# install copies them and the binaries carry $ORIGIN/../lib on their RPATH.
# ---------------------------------------------------------------------------
include(GNUInstallDirs)
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "/usr/foxburrow" CACHE PATH "install prefix" FORCE)
endif()
# Whatever GNUInstallDirs picks (lib64 on Fedora) is fine — but the RPATH below
# MUST be derived from it, never hardcoded. A hardcoded $ORIGIN/../lib against
# an installed lib64 silently misses the bundle, and the loader then falls
# through to whatever absolute libtorch path the build used, i.e. exactly the
# home directory this install exists to stop depending on. Verified with ldd on
# a staged tree rather than assumed.
set(FB_USER "makefoxbot" CACHE STRING "user:group that owns the installed tree and runs the unit")
option(FB_INSTALL_SYSTEMD_UNIT "Install the service unit and reload systemd on a root live install" ON)
set(FB_SYSTEMD_UNIT_DIR "/etc/systemd/system" CACHE PATH "Absolute systemd unit directory (DESTDIR is applied when staging)")
if(NOT IS_ABSOLUTE "${FB_SYSTEMD_UNIT_DIR}")
    message(FATAL_ERROR "FB_SYSTEMD_UNIT_DIR must be an absolute path")
endif()

# ONE RPATH FOR BOTH TREES, stamped at BUILD time.
#
# Not an install-time rewrite: ELF RPATH can only be shrunk in place, and the
# install RPATH is necessarily LONGER than the build one (it gains
# $ORIGIN/../lib), so CMake's rewrite fails outright with no patchelf on these
# hosts. Building with the final RPATH sidesteps that. It costs nothing: the
# absolute libtorch path keeps the build tree runnable in place, and
# $ORIGIN/../lib simply resolves to nothing there.
#
# INSTALL_RPATH_USE_LINK_PATH is OFF deliberately — it is what appends every
# link directory and made the string outgrow the original.
get_filename_component(_FB_TORCH_LIBS_DIR "${_TORCH_LIB_DIR}" ABSOLUTE)
set(FB_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}:${_FB_TORCH_LIBS_DIR}:/usr/lib64/nvshmem/13:/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib")

# ONLY THE DAEMON. The acceptance and benchmark tools (vmm_check, vdn_bench,
# st_read_check, ...) are development instruments: they are not run in
# production, several are EXCLUDE_FROM_ALL so a normal build never produces
# them, and listing them made a routine deploy abort on a missing benchmark.
# RPATH goes on EVERY target we build, so the tools stay runnable from the
# build tree and, just as importantly, so removing them from the install list
# does not change any target property and therefore does not force a relink on
# hosts that already built.
set(FB_RPATH_TARGETS foxburrowd vmm_check ledger_check layout_check ws_probe
                     st_roundtrip st_read_check vdn_bench veda_bench)
foreach(_t IN LISTS FB_RPATH_TARGETS)
    if(TARGET ${_t})
        set_target_properties(${_t} PROPERTIES
            BUILD_RPATH               "${FB_RPATH}"
            INSTALL_RPATH             "${FB_RPATH}"
            BUILD_WITH_INSTALL_RPATH  TRUE
            INSTALL_RPATH_USE_LINK_PATH FALSE)
    endif()
endforeach()

# Installed: the daemon, and nothing else.
install(TARGETS foxburrowd RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# The libtorch shared objects, from the directory the build used.
file(GLOB _FB_TORCH_SO "${_FB_TORCH_LIBS_DIR}/lib*.so*")
if(_FB_TORCH_SO)
    install(FILES ${_FB_TORCH_SO} DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()

# Tokenizer assets for the supported model families. The live configuration
# selects their paths.
install(DIRECTORY assets/ DESTINATION assets)

# EXAMPLE ONLY. The live settings.ini is operator state — copied in by hand
# once, never written by an install, or a deploy would silently revert tuning.
install(FILES conf/foxburrow.ini.example DESTINATION conf RENAME settings.ini.example)

# The unit template substitutes @FB_PREFIX@ and @FB_USER@. FB_PREFIX MUST be
# set here: it was not, so configure_file silently produced an empty string and
# shipped a unit reading "ExecStart=/bin/foxburrowd --config /conf/settings.ini".
# systemd accepted it, the service reported active, and the OLD process kept
# running — a broken deploy that looked like a working one. configure_file does
# not warn on an undefined @VAR@, so nothing catches this but reading the
# generated file.
set(FB_PREFIX "${CMAKE_INSTALL_PREFIX}")
configure_file(conf/foxburrow.service.in "${CMAKE_CURRENT_BINARY_DIR}/foxburrow.service" @ONLY)

# Fail the configure rather than install a unit with an empty path.
file(READ "${CMAKE_CURRENT_BINARY_DIR}/foxburrow.service" _fb_unit_text)
if(_fb_unit_text MATCHES "ExecStart=/bin/foxburrowd" OR _fb_unit_text MATCHES "@FB_")
    message(FATAL_ERROR "install: unit template did not substitute — refusing to "
                        "generate a unit with empty paths")
endif()
configure_file(cmake/post_install.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/fb_post_install.cmake" @ONLY)

install(DIRECTORY DESTINATION data/profiles)
install(DIRECTORY DESTINATION logs)
# Account, ownership and unit live in a real script file, not an install(CODE)
# string: that form needs every quote escaped through two levels of parsing,
# which is exactly how the first version shipped a syntax error that aborted
# the entire install.
install(SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/fb_post_install.cmake")

add_executable(job_lifetime_check EXCLUDE_FROM_ALL tests/job_lifetime_test.cpp)
target_link_libraries(job_lifetime_check PRIVATE foxburrow_core Threads::Threads)

add_executable(wait_clock_check EXCLUDE_FROM_ALL tests/wait_clock_check.cpp)
target_link_libraries(wait_clock_check PRIVATE foxburrow_core Threads::Threads)

add_executable(video_encoder_check EXCLUDE_FROM_ALL tests/video_encoder_check.cpp)
target_link_libraries(video_encoder_check PRIVATE foxburrow_core Threads::Threads)

add_executable(library_pressure_check EXCLUDE_FROM_ALL tests/library_pressure_check.cpp)
target_link_libraries(library_pressure_check PRIVATE foxburrow_core spdlog::spdlog_header_only Threads::Threads)

add_executable(nvfp4_ownership_check EXCLUDE_FROM_ALL tests/nvfp4_ownership_check.cpp)
target_link_libraries(nvfp4_ownership_check PRIVATE foxburrow_core Threads::Threads)

add_executable(geglu_check EXCLUDE_FROM_ALL tests/geglu_check.cpp)
target_link_libraries(geglu_check PRIVATE foxburrow_core Threads::Threads)

add_executable(ltx_temporal_check EXCLUDE_FROM_ALL tests/ltx_temporal_check.cpp)
target_link_libraries(ltx_temporal_check PRIVATE foxburrow_core Threads::Threads)

add_executable(anima_tok_check EXCLUDE_FROM_ALL tools/anima_tok_check.cpp)
target_link_libraries(anima_tok_check PRIVATE foxburrow_core Threads::Threads)

# gemma4_text_check — the Gemma 4 tokenizer and chat template against the
# reference (tools/llm/gemma4_text_reference.py): JSON lines in, JSON lines out.
add_executable(gemma4_text_check EXCLUDE_FROM_ALL tools/gemma4_text_check.cpp)
target_link_libraries(gemma4_text_check PRIVATE foxburrow_core Threads::Threads)

# gemma4_forward_check — the reference forward pass, for logit parity with
# vLLM (tools/llm/gemma4_forward_reference.py) on the same token ids.
add_executable(gemma4_forward_check EXCLUDE_FROM_ALL tools/gemma4_forward_check.cpp)
target_link_libraries(gemma4_forward_check PRIVATE foxburrow_core Threads::Threads)

# gemma4_kv_check — the KV page manager's invariants under scripted and random
# workloads (host only).
add_executable(gemma4_kv_check EXCLUDE_FROM_ALL tools/gemma4_kv_check.cpp)
target_link_libraries(gemma4_kv_check PRIVATE foxburrow_core Threads::Threads)

# gemma4_grammar_check — the structured-output and tool-call grammars on real
# token sequences (tools/llm/bot_tools.json: the bot's tool list), no card.
add_executable(gemma4_grammar_check EXCLUDE_FROM_ALL tools/gemma4_grammar_check.cpp)
target_link_libraries(gemma4_grammar_check PRIVATE foxburrow_core Threads::Threads)

# gemma4_vision_check — the vision tower against transformers' own
# (tools/llm/gemma4_vision_reference.py): preprocessing, layers, encodings.
add_executable(gemma4_vision_check EXCLUDE_FROM_ALL tools/gemma4_vision_check.cpp)
target_link_libraries(gemma4_vision_check PRIVATE foxburrow_core Threads::Threads)

# gemma4_engine_check — the batched, paged engine against the reference
# forward pass: greedy continuations must agree with every prompt in flight.
add_executable(gemma4_engine_check EXCLUDE_FROM_ALL tools/gemma4_engine_check.cpp)
target_link_libraries(gemma4_engine_check PRIVATE foxburrow_core Threads::Threads)

# gemma4_attention_check — the tensor-core attention kernels against the
# reference kernels on random paged data, and their times at 8K context.
add_executable(gemma4_attention_check EXCLUDE_FROM_ALL tools/gemma4_attention_check.cpp)
target_link_libraries(gemma4_attention_check PRIVATE foxburrow_core Threads::Threads)

# gemma4_sample_check — the batched sampler's top-k kernels against the host's
# draw (equal values, masked rows, k to 256), and their time.
add_executable(gemma4_sample_check EXCLUDE_FROM_ALL tools/gemma4_sample_check.cpp)
target_link_libraries(gemma4_sample_check PRIVATE foxburrow_core Threads::Threads)

# plan_eval_bench — a stored template's evaluation time alone, out of the daemon (the unified plan
# system): every variant of the given .tpl files evaluated at its own verified bindings.
add_executable(plan_eval_bench EXCLUDE_FROM_ALL tools/plan_eval_bench.cpp)
target_link_libraries(plan_eval_bench PRIVATE foxburrow_core Threads::Threads)

# plan_rules_check — §12's unit tests of the unified plan system, host-only (Meta tensors): every shape rule
# against LibTorch's own Meta kernels over random shapes, the expression pool against brute force, and the
# R1/R3 safety checks.
add_executable(plan_rules_check EXCLUDE_FROM_ALL tools/plan_rules_check.cpp)
target_link_libraries(plan_rules_check PRIVATE foxburrow_core Threads::Threads)

# gemma4_engine_bench — the engine's decode with several conversations at once
# at a given context, on real text, no reference (and profiler-captured).
add_executable(gemma4_engine_bench EXCLUDE_FROM_ALL tools/gemma4_engine_bench.cpp)
target_link_libraries(gemma4_engine_bench PRIVATE foxburrow_core Threads::Threads)

# gemma4_gemv_bench — the decode GEMVs' time and bandwidth at the model's
# shapes on random weights, graph-replayed, against a plain read's rate.
add_executable(gemma4_gemv_bench EXCLUDE_FROM_ALL tools/gemma4_gemv_bench.cpp)
target_link_libraries(gemma4_gemv_bench PRIVATE foxburrow_core Threads::Threads)

# checks — every check tool and bench above (each EXCLUDE_FROM_ALL, so an ordinary build never compiles them and
# they rotted unseen: video_encoder_check did not link for 11 days, job_lifetime_check did not compile; plan 7.8).
# Collected from the directory's own targets, so a new tool is in it without being listed. `ninja checks` builds
# them all; with FB_BUILD_CHECKS (glucose's build directory) every ordinary build does, so the next rot is a build
# error there. Off by default: the fleet's builds make only the daemon.
option(FB_BUILD_CHECKS "Build every check tool and bench with the ordinary build" OFF)
get_property(_fb_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
set(_fb_checks)
foreach(_t IN LISTS _fb_targets)
    get_target_property(_fb_excluded ${_t} EXCLUDE_FROM_ALL)
    get_target_property(_fb_type ${_t} TYPE)
    if(_fb_excluded AND _fb_type STREQUAL "EXECUTABLE")
        list(APPEND _fb_checks ${_t})
    endif()
endforeach()
if(FB_BUILD_CHECKS)
    add_custom_target(checks ALL)
else()
    add_custom_target(checks)
endif()
if(_fb_checks)
    add_dependencies(checks ${_fb_checks})
endif()
