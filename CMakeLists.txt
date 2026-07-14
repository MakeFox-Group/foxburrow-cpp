cmake_minimum_required(VERSION 3.27)

# CUDA toolchain MUST be configured before project(LANGUAGES CUDA), otherwise
# CMake's CUDA compiler detection runs without nvcc on PATH and without an
# arch list, then fails to identify the compiler. Both vars are repeated
# (idempotent) lower down for clarity.
if(NOT DEFINED CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # 89  — Ada Lovelace (RTX 40-series)
    # 120 — Blackwell consumer (RTX 50-series)
    set(CMAKE_CUDA_ARCHITECTURES 89-real 120-real 120-virtual)
endif()

project(foxburrow LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# FOX_DEBUG: opt-in compile flag enabling the fault-injection test harness
# (the "// ===== TEST INJECTION (FOX_DEBUG) =====" blocks). OFF by default so
# Release / production builds compile it out; enable with `cmake -DFOX_DEBUG=ON`.
option(FOX_DEBUG "Compile the opt-in fault-injection test harness" OFF)
if(FOX_DEBUG)
    add_compile_definitions(FOX_DEBUG)
    message(STATUS "FOX_DEBUG enabled — fault-injection test harness compiled IN")
endif()

# Release defaults to -O3 -DNDEBUG. Layer LTO on top.
include(CheckIPOSupported)
check_ipo_supported(RESULT _has_lto OUTPUT _lto_err)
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

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# libtorch — extracted to ~/libtorch by bootstrap. Override with -DTorch_DIR=...
if(NOT DEFINED Torch_DIR)
    set(Torch_DIR "$ENV{HOME}/libtorch/share/cmake/Torch")
endif()
find_package(Torch REQUIRED)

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

find_package(Boost REQUIRED COMPONENTS system)
find_package(spdlog REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(Threads REQUIRED)
find_package(PNG REQUIRED)
find_package(OpenSSL REQUIRED)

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

add_library(foxburrow_core STATIC
    src/affine_working_set.cpp
    src/harm_ms.cpp
    src/checksum.cpp
    src/clip_g.cpp
    src/clip_l.cpp
    src/component_manager.cpp
    src/cost_model.cpp
    src/demand_tracker.cpp
    src/dispatcher.cpp
    src/dtype.cpp
    src/event_bus.cpp
    src/eviction_planner.cpp
    src/pinned_host_cache.cpp
    src/gpu.cpp
    src/gpus.cpp
    src/model.cpp
    src/models.cpp
    src/models/aux_models.cpp
    src/models/upscaler_model.cpp
    src/numa.cpp
    src/gpu_runner.cpp
    src/job.cpp
    src/stage_decomposer.cpp
    src/stage_decomposers.cpp
    src/scheduler.cpp
    src/scheduler_driver.cpp
    src/stage_dag.cpp
    src/work_queue.cpp
    src/fp_cache.cpp
    src/http_server.cpp
    src/llama3.cpp
    src/llama3_tokenizer.cpp
    src/llava_projector.cpp
    src/lora.cpp
    src/model_registry.cpp
    src/noise_blend.cpp
    src/operators.cpp
    src/flow_match_sampler.cpp
    src/flux_vae.cpp
    src/pipeline.cpp
    src/birefnet.cpp
    src/birefnet_deform.cpp
    src/birefnet_swin.cpp
    src/bgremover_cache.cpp
    src/image_ops.cpp
    src/joycaption.cpp
    src/nf4.cpp
    src/fbcache.cpp
    src/runtime_tuning.cpp
    src/nf4_kernel.cu
    src/sage/fused/fused.cu
    src/sage/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.cu
    src/sage/sage_attention.cu
    src/flux2_dit.cpp
    src/flux2_vae.cpp
    src/flux2_pipeline.cpp
    src/progress.cpp
    src/sdxl_helpers.cpp
    src/stage.cpp                       # StageBus (legacy filename → stage_bus.hpp pair)
    src/stage_peak_meter.cpp
    src/traffic_stats.cpp
    src/upscale_op.cpp
    src/vae_cache.cpp
    src/vram_registry.cpp
    src/config.cpp
    src/png_writer.cpp
    src/pth_loader.cpp
    src/qwen3_encoder.cpp
    src/realesrgan.cpp
    src/regional.cpp
    src/qwen3_tokenizer.cpp
    src/t5_tokenizer.cpp
    src/cosmos_dit.cpp
    src/qwenimage_vae.cpp
    src/anima_pipeline.cpp
    src/s3_dit.cpp
    src/safetensors.cpp
    src/sdxl_checkpoint_loader.cpp
    src/weights.cpp
    src/pinned_slot_pool.cpp
    src/pinned_staging.cpp
    src/block_prefetcher.cpp
    src/fp8_native.cpp
    src/sampler.cpp
    src/brownian_tree.cpp
    src/siglip2.cpp
    src/image_io.cpp
    src/jtp3.cpp
    src/state_dict_loader.cpp
    src/tagger.cpp
    src/tagger_cache.cpp
    src/tiled_vae.cpp
    src/tokenization.cpp
    src/unet.cpp
    src/upscaler_cache.cpp
    src/vae.cpp
    src/vae_tile_selector.cpp
    src/weight_store.cpp
    src/zimage_pipeline.cpp
)
target_include_directories(foxburrow_core PUBLIC include)
target_include_directories(foxburrow_core PRIVATE third_party)
target_link_libraries(foxburrow_core PUBLIC
    ${TORCH_LIBRARIES}
    ${TORCH_CUPTI_LIBRARY}
    ${NVSHMEM_HOST_LIBRARY}
    Boost::system
    nlohmann_json::nlohmann_json
    OpenSSL::Crypto
    PNG::PNG
    spdlog::spdlog_header_only
    # NVML — thermal/power throttle probe. Linked dynamically because
    # libnvidia-ml.so ships with the driver, not CUDA. Optional via
    # dlopen-fallback inside Gpu::start_nvml_probe, but the simplest
    # path is just to link.
    nvidia-ml
)
# RPATH the nvshmem dir into anything linking foxburrow_core so the daemon
# binary resolves libnvshmem_host.so.3 without LD_LIBRARY_PATH at runtime.
# --disable-new-dtags is critical: it emits DT_RPATH instead of DT_RUNPATH,
# and only DT_RPATH propagates to transitive sharedlib loads. libtorch_nvshmem.so
# is loaded transitively by libtorch.so and needs libnvshmem_host.so.3 — without
# DT_RPATH, our RUNPATH only resolves DIRECT NEEDED entries and the transitive
# nvshmem load fails at runtime.
set_property(TARGET foxburrow_core APPEND PROPERTY
    INTERFACE_LINK_OPTIONS
        "-Wl,-rpath,${NVSHMEM_LIB_DIR}"
        "-Wl,--disable-new-dtags")
target_compile_options(foxburrow_core PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(smoke src/smoke.cpp)
target_link_libraries(smoke PRIVATE
    foxburrow_core
    Boost::system
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(smoke PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(inspect src/inspect.cpp)
target_link_libraries(inspect PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(inspect PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(test_pth src/test_pth.cpp)
target_link_libraries(test_pth PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_brownian_tree src/test_brownian_tree.cpp)
target_link_libraries(test_brownian_tree PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_affine_working_set src/test_affine_working_set.cpp)
target_link_libraries(test_affine_working_set PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_harm_ms src/test_harm_ms.cpp)
target_link_libraries(test_harm_ms PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_cutover_automaton src/test_cutover_automaton.cpp)
target_link_libraries(test_cutover_automaton PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_bandwidth_broker src/test_bandwidth_broker.cpp)
target_link_libraries(test_bandwidth_broker PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_component_registry src/test_component_registry.cpp)
target_link_libraries(test_component_registry PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_flux2 src/test_flux2.cpp)
target_link_libraries(test_flux2 PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_anima src/test_anima.cpp)
target_link_libraries(test_anima PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_tagger src/test_tagger.cpp)
target_link_libraries(test_tagger PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

## test_stage_scheduler — retired with the legacy StageScheduler.

add_executable(test_jtp3 src/test_jtp3.cpp)
target_link_libraries(test_jtp3 PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_bgremove src/test_bgremove.cpp)
target_link_libraries(test_bgremove PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_xfer src/test_xfer.cpp)
target_link_libraries(test_xfer PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_split src/test_split.cpp)
target_link_libraries(test_split PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_generate_batch src/test_generate_batch.cpp)
target_link_libraries(test_generate_batch PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_fusion_bench src/test_fusion_bench.cpp)
target_link_libraries(test_fusion_bench PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_realesrgan src/test_realesrgan.cpp)
target_link_libraries(test_realesrgan PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_regional src/test_regional.cpp)
target_link_libraries(test_regional PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_joycaption src/test_joycaption.cpp)
target_link_libraries(test_joycaption PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_clip_l src/test_clip_l.cpp)
target_link_libraries(test_clip_l PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_clip_l PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(test_generate src/test_generate.cpp)
target_link_libraries(test_generate PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_generate PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(foxburrowd src/main.cpp src/jemalloc_conf.cpp)
target_link_libraries(foxburrowd PRIVATE
    ${JEMALLOC_LIBRARY}   # FIRST so its malloc/free interpose over libc's
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_event_bus src/test_event_bus.cpp)
target_link_libraries(test_event_bus PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_event_bus PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(test_gpu src/test_gpu.cpp)
target_link_libraries(test_gpu PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_gpu PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(test_cost_model src/test_cost_model.cpp)
target_link_libraries(test_cost_model PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_cost_model PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(test_numa src/test_numa.cpp)
target_link_libraries(test_numa PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_numa PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(test_pinned_pool_numa src/test_pinned_pool_numa.cpp)
target_link_libraries(test_pinned_pool_numa PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_pinned_pool_numa PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(test_eviction_planner src/test_eviction_planner.cpp)
target_link_libraries(test_eviction_planner PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_eviction_planner PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(test_models src/test_models.cpp)
target_link_libraries(test_models PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_models PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(test_work_queue src/test_work_queue.cpp)
target_link_libraries(test_work_queue PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_work_queue PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(test_stage_pool src/test_stage_pool.cpp)
target_link_libraries(test_stage_pool PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(test_demand_and_mirror src/test_demand_and_mirror.cpp)
target_link_libraries(test_demand_and_mirror PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_demand_and_mirror PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(test_scheduler src/test_scheduler.cpp)
target_link_libraries(test_scheduler PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_scheduler PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(test_stage_decomposers src/test_stage_decomposers.cpp)
target_link_libraries(test_stage_decomposers PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_stage_decomposers PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(test_stage_e2e_tag src/test_stage_e2e_tag.cpp)
target_link_libraries(test_stage_e2e_tag PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_stage_e2e_tag PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)

add_executable(bw_bench src/bw_bench.cpp)
target_link_libraries(bw_bench PRIVATE
    spdlog::spdlog_header_only
    Threads::Threads
    ${TORCH_LIBRARIES}
    ${TORCH_CUPTI_LIBRARY}
)
target_compile_options(foxburrowd PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:-Wall -Wextra -Wpedantic>
)
