#include "foxburrow/image_preparation.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include <algorithm>
namespace foxburrow {
torch::Tensor ImagePreparationGraph::decode(const std::vector<std::uint8_t>& bytes,
                                            const ImageDecodePlan& plan) {
    if (!trace_) return decode_image_bytes(bytes.data(), bytes.size(), plan, allocate_);
    native_peak_ = std::max(native_peak_, checked_resource_add(trace_->live_bytes(), plan.peak_bytes));
    // Include allocator padding and JPEG's trailing byte in physical ownership,
    // while exposing only the actual pixel view to the expression graph.
    auto storage = torch::empty({static_cast<int64_t>(plan.output_bytes)},
        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kMeta));
    return storage.narrow(0, 0, static_cast<int64_t>(plan.height) * plan.width * plan.channels)
                  .view({plan.height,plan.width,plan.channels});
}
torch::Tensor ImagePreparationGraph::resize(const torch::Tensor& source, int height, int width) {
    const auto scratch = plan_lanczos_resize_u8(source.size(0), source.size(1), source.size(2), height, width);
    auto output = lanczos_resize_u8(source, height, width, allocate_, scratch);
    if (trace_) native_peak_ = std::max(native_peak_, checked_resource_add(trace_->live_bytes(), scratch));
    return output;
}
std::size_t ImagePreparationGraph::peak_bytes() const {
    if (!trace_) throw std::logic_error("physical image graph has no metadata trace");
    return std::max(trace_->peak_bytes(), native_peak_);
}
}
