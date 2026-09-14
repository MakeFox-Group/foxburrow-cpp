#pragma once
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>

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
// Shape placeholders carry no physical storage. Keep their TensorImpl identity
// when binding the final prepared representation so registered parameters and
// module members continue to refer to the same tensor. Autograd execution is
// excluded; shape/dtype validation belongs to the representation loader.
inline void bind_inference_tensor(at::Tensor target, const at::Tensor& storage) {
    TORCH_CHECK(target.defined() && storage.defined(), "inference tensor binding requires defined tensors");
    TORCH_CHECK(target.layout() == at::kStrided && storage.layout() == at::kStrided,
                "inference tensor binding requires dense strided tensors");
    if (target.is_meta() != storage.is_meta()) {
        TORCH_CHECK(!at::GradMode::is_enabled(), "shape storage binding cannot run with autograd enabled");
        target.unsafeGetTensorImpl()->shallow_copy_from(storage.getIntrusivePtr());
    } else {
        target.set_data(storage);
    }
}
namespace nn {
inline at::TensorOptions construction_options(at::TensorOptions options = {}) {
    return constructing_shape_module ? options.device(at::kMeta) : options;
}
inline at::Tensor construction_empty(at::IntArrayRef shape, at::TensorOptions options = {}) {
    return at::empty(shape, construction_options(options));
}
}
}
