#pragma once
#include "foxburrow/image_io.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
namespace foxburrow {
// Executes the same CPU image expression graph on metadata or on already
// admitted storage. Native codec/resize working peaks join the tensor trace.
class ImagePreparationGraph {
public:
    explicit ImagePreparationGraph(MetaAllocationTraceScope& trace) : trace_(&trace) {}
    explicit ImagePreparationGraph(ImageStorageAllocator allocate) : allocate_(std::move(allocate)) {}
    torch::Tensor decode(const std::vector<std::uint8_t>& bytes, const ImageDecodePlan& plan);
    torch::Tensor resize(const torch::Tensor& source, int height, int width);
    std::size_t peak_bytes() const;
private:
    MetaAllocationTraceScope* trace_ = nullptr;
    ImageStorageAllocator allocate_;
    std::size_t native_peak_ = 0;
};
}
