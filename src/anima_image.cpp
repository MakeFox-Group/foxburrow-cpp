#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/anima_image.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/image_preparation.hpp"
#include "foxburrow/host_tensor_allocation.hpp"
#include "foxburrow/cpu_preparation_scope.hpp"
#include "foxburrow/content_digest.hpp"
#include "foxburrow/inpaint_common.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/vmm_space.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
namespace foxburrow {
namespace {
// The encoded picture a plan prepares: the request's source image, or one of its references.
const EncodedImageBytes& source_of(const GenerateParams& req, int reference) {
    if (reference < 0) return req.init_image;
    if (static_cast<std::size_t>(reference) >= req.ref_images.size())
        throw std::logic_error("image preparation names a reference picture the request does not carry");
    return req.ref_images[static_cast<std::size_t>(reference)];
}
ContentKey image_key(const GenerateParams& req, int width, int height, bool box_only, int reference = -1) {
    ContentDigest digest;
    if (reference >= 0) {
        // A reference is its own bytes at a size: nothing of the request's mask or crop.
        const auto& source = source_of(req,reference);
        digest.field("image-reference-input-v1");
        digest.field(std::string_view(reinterpret_cast<const char*>(source.data()),source.size()));
        digest.integer(width); digest.integer(height);
        return {ModelRef{ModelFamily::Anima, ModelSubkind::AnimaVae, "Reference image inputs"},
            payload_hash_of(digest.finish())};
    }
    digest.field(box_only ? "anima-image-box-v1" : "anima-image-input-v1");
    if (!box_only) digest.field(std::string_view(reinterpret_cast<const char*>(req.init_image.data()),req.init_image.size()));
    digest.field(std::string_view(reinterpret_cast<const char*>(req.init_mask.data()),req.init_mask.size()));
    digest.integer(width); digest.integer(height); digest.integer(req.mask_invert);
    digest.integer(req.mask_blur); digest.integer(req.inpaint_full_res); digest.integer(req.inpaint_full_res_padding);
    digest.integer(req.hires_upscale > 1.001f);
    return {ModelRef{ModelFamily::Anima, ModelSubkind::AnimaVae, box_only ? "Anima mask box" : "Anima image inputs"},
        payload_hash_of(digest.finish())};
}
torch::Tensor normalized_image(torch::Tensor source, bool signed_range, bool invert = false) {
    auto image = source.to(torch::kFloat32);
    const auto divisor = torch::full({},255.0f,image.options());
    image.div_(divisor);
    if (signed_range) {
        const auto scale = torch::full({},2.0f,image.options());
        const auto offset = torch::full({},1.0f,image.options());
        image.mul_(scale).sub_(offset);
    } else if (invert) {
        const auto one = torch::full({},1.0f,image.options());
        image = one - image;
    }
    return image.permute({2,0,1}).contiguous().unsqueeze(0);
}
torch::Tensor box_mask(const GenerateParams& req, const ImageDecodePlan& decode,
    int width, int height, ImagePreparationGraph& graph) {
    auto mask = graph.decode(req.init_mask,decode);
    if (mask.size(2) > 1) mask = mask.slice(2,0,1).contiguous();
    if (mask.size(0) != height || mask.size(1) != width)
        mask = graph.resize(mask.expand({mask.size(0),mask.size(1),3}).contiguous(),height,width)
                    .slice(2,0,1).contiguous();
    auto normalized = normalized_image(mask,false,req.mask_invert);
    if (req.mask_blur > 0) normalized = mask_feather_cpu(normalized,req.mask_blur);
    return normalized;
}
class AnimaBoxModel final : public HostOnlyModel {
public:
    AnimaBoxModel(ContentKey key, AnimaImageBox value) : HostOnlyModel(std::move(key)), box(value) {}
    std::size_t host_bytes() const noexcept override { return 0; }
    AnimaImageBox box;
};
AnimaImageBox prepare_box(const GenerateParams& req, const ImageDecodePlan& decode, int width, int height) {
    if (!inpaint_only_masked(req)) return {};
    auto key = image_key(req,width,height,true);
    auto& pool = ModelCache::system().pool_for(key.type());
    auto base = pool.get_or_prepare(key,[&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
        std::size_t peak;
        {
            MetaAllocationTraceScope trace(256);
            ImagePreparationGraph graph(trace);
            const auto mask = box_mask(req,decode,width,height,graph);
            peak = graph.peak_bytes();
        }
        ModelPool::Transaction transaction(pool,peak);
        preparation.reserve(0);
        const auto allocate = pool.storage_allocator(key);
        HostTensorAllocationScope tensors(allocate,peak);
        ImagePreparationGraph graph(allocate);
        const auto mask = box_mask(req,decode,width,height,graph);
        AnimaImageBox box;
        if (crop_region(mask,req.inpaint_full_res_padding,width,height,box.x1,box.y1,box.x2,box.y2)) {
            expand_region(box.x1,box.y1,box.x2,box.y2,width,height,width,height);
            box.full_res = box.x2 - box.x1 >= 8 && box.y2 - box.y1 >= 8;
        }
        return std::make_shared<AnimaBoxModel>(key,box);
    });
    const auto owner = std::dynamic_pointer_cast<AnimaBoxModel>(base);
    if (!owner) throw std::logic_error("Anima mask box cache type mismatch");
    return owner->box;
}
PreparedAnimaImage transform(const GenerateParams& req, const AnimaImagePreparationPlan& plan,
    ImagePreparationGraph& graph) {
    PreparedAnimaImage output; output.width = plan.width; output.height = plan.height; output.box = plan.box;
    auto image = to_rgb_hwc(graph.decode(source_of(req,plan.reference),plan.image));
    if (image.size(0) != plan.height || image.size(1) != plan.width)
        image = graph.resize(image,plan.height,plan.width);
    output.original = normalized_image(image,true);
    if (plan.reference >= 0) { output.cropped = output.original; return output; }
    if (plan.box.full_res) {
        auto cropped = image.slice(0,plan.box.y1,plan.box.y2).slice(1,plan.box.x1,plan.box.x2).contiguous();
        output.cropped = normalized_image(graph.resize(cropped,plan.height,plan.width),true);
    } else output.cropped = output.original;
    if (plan.mask) {
        auto mask = graph.decode(req.init_mask,*plan.mask);
        if (mask.size(2) > 1) mask = mask.slice(2,0,1).contiguous();
        if (mask.size(0) != plan.height || mask.size(1) != plan.width)
            mask = graph.resize(mask,plan.height,plan.width);
        output.mask_original = normalized_image(mask,false,req.mask_invert);
        if (plan.box.full_res) {
            auto cropped = mask.slice(0,plan.box.y1,plan.box.y2).slice(1,plan.box.x1,plan.box.x2).contiguous();
            output.mask_cropped = normalized_image(graph.resize(cropped,plan.height,plan.width),false,req.mask_invert);
        } else output.mask_cropped = output.mask_original;
    }
    return output;
}
class AnimaImageModel final : public HostOnlyModel {
public:
    AnimaImageModel(ContentKey key, std::shared_ptr<const PreparedAnimaImage> value)
        : HostOnlyModel(std::move(key)), image(std::move(value)) {}
    std::size_t host_bytes() const noexcept override {
        std::size_t bytes = 0; for (const auto& slab : image->storage) bytes += slab->capacity(); return bytes;
    }
    void for_each_host_alloc(const HostAllocationVisitor& visitor) const override {
        for (const auto& slab : image->storage) visitor(slab.get(),slab->capacity(),slab->accounting_owner());
    }
    std::shared_ptr<const PreparedAnimaImage> image;
};
}
AnimaImagePreparationPlan plan_anima_image(const GenerateParams& req, int width, int height, int reference) {
    if (fb::ExecutionScope::current()) throw std::logic_error("Anima image preparation requires a CPU stage");
    torch::NoGradGuard no_grad;
    CpuPreparationThreadScope threads;
    AnimaImagePreparationPlan plan;
    const auto& source = source_of(req,reference);
    plan.reference = reference;
    plan.image = plan_image_decode(source.data(),source.size());
    plan.width = width > 0 ? width : plan.image.width;
    plan.height = height > 0 ? height : plan.image.height;
    plan.key = image_key(req,plan.width,plan.height,false,reference);
    if (reference < 0 && !req.init_mask.empty()) {
        plan.mask = plan_image_decode(req.init_mask.data(),req.init_mask.size());
        // This phase returns only coordinates. No decoded mask or partial
        // source master can survive into a deferred image/source transaction.
        plan.box = prepare_box(req,*plan.mask,plan.width,plan.height);
    }
    MetaAllocationTraceScope trace(256);
    ImagePreparationGraph graph(trace);
    const auto output = transform(req,plan,graph);
    plan.peak_bytes = graph.peak_bytes();
    plan.destination_bytes = trace.live_bytes();
    return plan;
}
std::shared_ptr<const PreparedAnimaImage> prepare_anima_image(
    const GenerateParams& req, const AnimaImagePreparationPlan& plan) {
    if (fb::ExecutionScope::current()) throw std::logic_error("Anima image preparation requires a CPU stage");
    if (image_key(req,plan.width,plan.height,false,plan.reference) != plan.key) throw std::logic_error("Anima image changed after planning");
    torch::NoGradGuard no_grad;
    CpuPreparationThreadScope threads;
    auto& pool = ModelCache::system().pool_for(plan.key.type());
    const auto base = pool.get_or_prepare(plan.key,[&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
        ModelPool::Transaction transaction(pool,plan.peak_bytes);
        preparation.reserve(0);
        const auto allocate = pool.storage_allocator(plan.key);
        HostTensorAllocationScope tensors(allocate,plan.peak_bytes);
        ImagePreparationGraph graph(allocate);
        auto result = std::make_shared<PreparedAnimaImage>(transform(req,plan,graph));
        for (const auto& tensor : {result->original,result->cropped,result->mask_original,result->mask_cropped}) {
            if (!tensor.defined()) continue;
            auto storage = host_tensor_storage(tensor);
            if (!storage) throw std::logic_error("Anima image output has no funded owner");
            if (std::find(result->storage.begin(),result->storage.end(),storage) == result->storage.end())
                result->storage.push_back(std::move(storage));
        }
        auto model = std::make_shared<AnimaImageModel>(plan.key,std::move(result));
        if (model->host_bytes() != plan.destination_bytes) throw std::logic_error("Anima prepared image storage differs from plan");
        return model;
    });
    const auto model = std::dynamic_pointer_cast<AnimaImageModel>(base);
    if (!model) throw std::logic_error("Anima prepared image cache type mismatch");
    return std::shared_ptr<const PreparedAnimaImage>(model,model->image.get());
}
const PreparedAnimaImage& prepared_picture(const GenerateParams& request, const char* family) {
    if (!request.prepared_anima_image)
        throw PlannedBeforePreparation(std::string(family) + " image GPU stage has no CPU-prepared inputs");
    return *request.prepared_anima_image;
}
}
