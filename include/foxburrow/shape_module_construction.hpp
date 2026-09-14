#pragma once
#include <ATen/ATen.h>

namespace foxburrow {
inline thread_local bool constructing_shape_module = false;
class ShapeModuleConstructionScope {
public:
    ShapeModuleConstructionScope() : previous_(constructing_shape_module) { constructing_shape_module = true; }
    ~ShapeModuleConstructionScope() { constructing_shape_module = previous_; }
    ShapeModuleConstructionScope(const ShapeModuleConstructionScope&) = delete;
    ShapeModuleConstructionScope& operator=(const ShapeModuleConstructionScope&) = delete;
private:
    bool previous_;
};
namespace nn {
inline at::TensorOptions construction_options(at::TensorOptions options = {}) {
    return constructing_shape_module ? options.device(at::kMeta) : options;
}
inline at::Tensor construction_empty(at::IntArrayRef shape, at::TensorOptions options = {}) {
    return at::empty(shape, construction_options(options));
}
}
}
