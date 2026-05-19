cmake_minimum_required(VERSION 3.27)
project(foxburrow LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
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

# Point CMake at the system CUDA toolkit (nvcc isn't in default PATH on this box).
if(NOT DEFINED CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()
# Target arches:
#   89 — Ada Lovelace (RTX 40-series: 4060 Ti, 4070 SUPER, etc.)
#   120 — Blackwell consumer (RTX 50-series: 5070, 5080, 5090)
# The trailing PTX (compute_120) is JIT'd by the driver onto any future arch,
# so this binary forward-compats to whatever ships after Blackwell.
# Override at configure time if building for a different host.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89-real 120-real 120-virtual)
endif()
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# libtorch — extracted to ~/libtorch by bootstrap. Override with -DTorch_DIR=...
if(NOT DEFINED Torch_DIR)
    set(Torch_DIR "$ENV{HOME}/libtorch/share/cmake/Torch")
endif()
find_package(Torch REQUIRED)

# libtorch's libkineto.a (profiler) references libcupti, which lives bundled in
# libtorch/lib with a hash suffix and isn't added to TORCH_LIBRARIES. Pin it.
get_filename_component(_TORCH_LIB_DIR "${Torch_DIR}/../../../lib" ABSOLUTE)
file(GLOB _TORCH_CUPTI "${_TORCH_LIB_DIR}/libcupti*.so*")
if(_TORCH_CUPTI)
    list(GET _TORCH_CUPTI 0 TORCH_CUPTI_LIBRARY)
    message(STATUS "Using bundled CUPTI: ${TORCH_CUPTI_LIBRARY}")
else()
    message(FATAL_ERROR "Could not find bundled CUPTI in ${_TORCH_LIB_DIR}")
endif()

find_package(Boost REQUIRED COMPONENTS system)
find_package(spdlog REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(Threads REQUIRED)
find_package(PNG REQUIRED)
find_package(OpenSSL REQUIRED)

# TensorRT (system install — Fedora `tensorrt-devel` package). Headers in
# /usr/include, libs in /usr/lib64. We link nvinfer + nvinfer_plugin; the
# ONNX parser is intentionally NOT linked (we build the RRDBNet INetworkDefinition
# directly in C++, no Python/ONNX runtime dependency).
find_path(TRT_INCLUDE_DIR NvInfer.h REQUIRED)
find_library(TRT_NVINFER_LIB nvinfer REQUIRED)
find_library(TRT_NVINFER_PLUGIN_LIB nvinfer_plugin REQUIRED)
message(STATUS "TensorRT: include=${TRT_INCLUDE_DIR} libs=${TRT_NVINFER_LIB};${TRT_NVINFER_PLUGIN_LIB}")

# libtorch ships its own CUDA runtime (cudart, cublas, cudnn) in libtorch/lib.
# RPATH it in so we don't need LD_LIBRARY_PATH at runtime.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)

add_library(foxburrow_core STATIC
    src/checksum.cpp
    src/clip_g.cpp
    src/clip_l.cpp
    src/component_manager.cpp
    src/dispatcher.cpp
    src/dtype.cpp
    src/file_cache.cpp
    src/fp_cache.cpp
    src/http_server.cpp
    src/llama3.cpp
    src/llama3_tokenizer.cpp
    src/llava_projector.cpp
    src/lora.cpp
    src/model_registry.cpp
    src/operators.cpp
    src/flow_match_sampler.cpp
    src/flux_vae.cpp
    src/pipeline.cpp
    src/birefnet.cpp
    src/birefnet_deform.cpp
    src/birefnet_swin.cpp
    src/bgremover_cache.cpp
    src/image_ops.cpp
    src/job_store.cpp
    src/joycaption.cpp
    src/nf4.cpp
    src/nf4_kernel.cu
    src/layout_planner.cpp
    src/scheduler.cpp
    src/sdxl_helpers.cpp
    src/sdxl_stages.cpp
    src/stage.cpp
    src/stage_peak_meter.cpp
    src/stage_scheduler.cpp
    src/traffic_stats.cpp
    src/trt_rrdbnet.cpp
    src/upscale_op.cpp
    src/vae_cache.cpp
    src/vlm_cache.cpp
    src/vram_registry.cpp
    src/config.cpp
    src/png_writer.cpp
    src/pth_loader.cpp
    src/qwen3_encoder.cpp
    src/realesrgan.cpp
    src/regional.cpp
    src/qwen3_tokenizer.cpp
    src/s3_dit.cpp
    src/safetensors.cpp
    src/pinned_slot_pool.cpp
    src/sampler.cpp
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
target_include_directories(foxburrow_core PRIVATE third_party ${TRT_INCLUDE_DIR})
target_link_libraries(foxburrow_core PUBLIC
    ${TORCH_LIBRARIES}
    ${TORCH_CUPTI_LIBRARY}
    ${TRT_NVINFER_LIB}
    ${TRT_NVINFER_PLUGIN_LIB}
    Boost::system
    nlohmann_json::nlohmann_json
    OpenSSL::Crypto
    PNG::PNG
    spdlog::spdlog_header_only
)
target_compile_options(foxburrow_core PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-Wall -Wextra -Wpedantic>
)

add_executable(smoke src/smoke.cpp)
target_link_libraries(smoke PRIVATE
    foxburrow_core
    Boost::system
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(smoke PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-Wall -Wextra -Wpedantic>
)

add_executable(inspect src/inspect.cpp)
target_link_libraries(inspect PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(inspect PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-Wall -Wextra -Wpedantic>
)

add_executable(test_pth src/test_pth.cpp)
target_link_libraries(test_pth PRIVATE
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

add_executable(test_stage_scheduler src/test_stage_scheduler.cpp)
target_link_libraries(test_stage_scheduler PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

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

add_executable(test_trt_upscale src/test_trt_upscale.cpp)
target_link_libraries(test_trt_upscale PRIVATE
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
    $<$<CXX_COMPILER_ID:GNU>:-Wall -Wextra -Wpedantic>
)

add_executable(test_generate src/test_generate.cpp)
target_link_libraries(test_generate PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)
target_compile_options(test_generate PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-Wall -Wextra -Wpedantic>
)

add_executable(foxburrowd src/main.cpp)
target_link_libraries(foxburrowd PRIVATE
    foxburrow_core
    spdlog::spdlog_header_only
    Threads::Threads
)

add_executable(bw_bench src/bw_bench.cpp)
target_link_libraries(bw_bench PRIVATE
    spdlog::spdlog_header_only
    Threads::Threads
    ${TORCH_LIBRARIES}
    ${TORCH_CUPTI_LIBRARY}
)
target_compile_options(foxburrowd PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-Wall -Wextra -Wpedantic>
)
