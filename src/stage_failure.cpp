#include "foxburrow/stage_failure.hpp"

#include <algorithm>

#include "foxburrow/events.hpp"
#include "foxburrow/stage.hpp"

namespace foxburrow {

bool cuda_failure_text(const std::string& m) {
    return m.find("CUDA error") != std::string::npos
        || m.find("CUDA_ERROR") != std::string::npos
        || m.find("cudaError") != std::string::npos
        || m.find("cudaMalloc") != std::string::npos
        || m.find("CUBLAS_STATUS") != std::string::npos
        || m.find("cuBLAS") != std::string::npos
        || m.find("cuDNN") != std::string::npos
        || m.find("CUDNN_STATUS") != std::string::npos
        || m.find("unknown error") != std::string::npos
        || m.find("native CUDA code ") != std::string::npos
        || m.find("native CUDA inventory ") != std::string::npos
        || is_sticky_gpu_fault(m);
}

bool dead_card_text(const std::string& m) {
    return m.find("memory is poisoned (dying context)") != std::string::npos;
}

bool is_oom_text(const std::string& m) {
    return m.find("out of memory") != std::string::npos   // ("CUDA out of memory" too)
        // cuBLAS/cuDNN handle/workspace alloc failures are VRAM pressure too (the prod cublasCreate flood):
        // they go through the hard-evict-and-retry backstop instead of hard-failing the job.
        || m.find("CUBLAS_STATUS_ALLOC_FAILED") != std::string::npos
        || m.find("CUDNN_STATUS_ALLOC_FAILED") != std::string::npos
        || m.find("cublasCreate") != std::string::npos
        // NVENC resource failures are VRAM pressure in the FOREIGN region (sessions/surfaces allocate
        // driver-side, outside the carve). The backstop's hard-evict + emptyCache returns stock-held
        // segments to the driver, exactly the pool NVENC draws from, so the retry genuinely can succeed.
        // This is the open-path phrasing; the init path says "out of memory".
        || m.find("out of VRAM headroom") != std::string::npos;
}

bool work_withdrawn(const Stage& stage) {
    const auto members = stage.composite_members();
    if (!members.empty())
        return std::all_of(members.begin(), members.end(),
                           [](const auto& member) { return member->withdrawn(); });
    return stage.withdrawn();
}

WithdrawnFailure withdrawn_failure(const Stage* work, const std::string& what_text) {
    if (!work || !work_withdrawn(*work)) return WithdrawnFailure::NotWithdrawn;
    // The broad tests read the failure's own line (a c10::Error's backtrace names cuDNN and cudaMalloc
    // frames whatever failed); a dead card and a sticky fault are said in phrases no backtrace holds, so
    // they are looked for in all of it (a wrapper may put its own words on the first line).
    const std::string what = failure_head(what_text);
    if (dead_card_text(what_text) || is_sticky_gpu_fault(what_text)
        || classify_error(what) == ErrorClass::GpuFault
        || (cuda_failure_text(what) && !is_oom_text(what)))
        return WithdrawnFailure::CardFault;
    return WithdrawnFailure::Cancel;   // OOM, byte-gate, capacity, validation, preparation unwound, anything else
}

const char* withdrawn_state(const Stage& stage) {
    const auto members = stage.composite_members();
    const auto state = members.empty() || !members.front() ? stage.state() : members.front()->state();
    return state == StageState::Cancelled ? "Cancelled" : "Failed";
}

std::string failure_head(const std::string& what) {
    return what.substr(0, what.find('\n'));
}

}  // namespace foxburrow
