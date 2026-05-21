// test_v2_pipelines — SDXL/ZImage/Flux2 decompose shapes.

#include "foxburrow/v2/job.hpp"
#include "foxburrow/v2/pipeline.hpp"
#include "foxburrow/v2/pipelines.hpp"

#include <algorithm>
#include <cstdio>

namespace {

int failures = 0;

#define EXPECT(cond)                                                        \
    do {                                                                    \
        if (!(cond)) {                                                      \
            ++failures;                                                     \
            std::fprintf(stderr, "FAIL %s:%d  %s\n",                        \
                         __FILE__, __LINE__, #cond);                        \
        }                                                                   \
    } while (0)

using namespace foxburrow;
using namespace foxburrow::v2;

bool has_op(const std::vector<std::shared_ptr<Stage>>& v, const std::string& tag) {
    return std::any_of(v.begin(), v.end(),
        [&](const auto& s) { return s->op_tag() == tag; });
}

void test_sdxl_decompose_base() {
    PipelineRegistry::reset_for_tests();
    register_all_v2_pipelines();
    GenerateParams p;
    p.model_label = "xavier_v10";
    auto j = std::make_shared<GenerateJob>("g1", ModelFamily::SDXL, p);
    PipelineCtx ctx{j->id(), j->sched_class()};
    auto stages = j->decompose(ctx);
    EXPECT(has_op(stages, "sdxl_text_encode_pos"));
    EXPECT(has_op(stages, "sdxl_text_encode_neg"));
    EXPECT(has_op(stages, "sdxl_init_latent"));
    EXPECT(has_op(stages, "sdxl_denoise_base"));
    EXPECT(has_op(stages, "sdxl_vae_decode_final"));
    EXPECT(has_op(stages, "sdxl_finalize"));
    EXPECT(!has_op(stages, "sdxl_esrgan"));
    EXPECT(stages.size() == 6);
}

void test_sdxl_decompose_hires() {
    PipelineRegistry::reset_for_tests();
    register_all_v2_pipelines();
    GenerateParams p;
    p.model_label = "xavier_v10";
    p.hires_upscale = 2.0;
    p.hires_upscaler = "RealESRGAN_x2plus";
    auto j = std::make_shared<GenerateJob>("g1h", ModelFamily::SDXL, p);
    PipelineCtx ctx{j->id(), j->sched_class()};
    auto stages = j->decompose(ctx);
    EXPECT(has_op(stages, "sdxl_esrgan"));
    EXPECT(has_op(stages, "sdxl_vae_encode_hires"));
    EXPECT(has_op(stages, "sdxl_denoise_hires"));
    EXPECT(has_op(stages, "sdxl_vae_decode_hires"));
    EXPECT(stages.size() == 10);   // base 6 + hires 4
    EXPECT(j->sched_class() == SchedulingClass::GenerateHires);
}

void test_zimage_decompose() {
    PipelineRegistry::reset_for_tests();
    register_all_v2_pipelines();
    GenerateParams p; p.model_label = "z_image_turbo_bf16";
    auto j = std::make_shared<GenerateJob>("z1", ModelFamily::ZImage, p);
    PipelineCtx ctx{j->id(), j->sched_class()};
    auto stages = j->decompose(ctx);
    EXPECT(has_op(stages, "zimage_text_encode"));
    EXPECT(has_op(stages, "zimage_dit_sample"));
    EXPECT(has_op(stages, "zimage_vae_decode"));
    EXPECT(has_op(stages, "zimage_finalize"));
    EXPECT(stages.size() == 4);
}

void test_flux2_decompose() {
    PipelineRegistry::reset_for_tests();
    register_all_v2_pipelines();
    GenerateParams p; p.model_label = "flux2_klein_9b";
    auto j = std::make_shared<GenerateJob>("f1", ModelFamily::Flux2, p);
    PipelineCtx ctx{j->id(), j->sched_class()};
    auto stages = j->decompose(ctx);
    EXPECT(has_op(stages, "flux2_text_encode"));
    EXPECT(has_op(stages, "flux2_dit_sample"));
    EXPECT(has_op(stages, "flux2_vae_decode"));
    EXPECT(has_op(stages, "flux2_finalize"));
    EXPECT(stages.size() == 4);
}

void test_each_stage_has_expected_vram_cost() {
    PipelineRegistry::reset_for_tests();
    register_all_v2_pipelines();
    GenerateParams p; p.model_label = "f";
    auto j = std::make_shared<GenerateJob>("f2", ModelFamily::Flux2, p);
    PipelineCtx ctx{j->id(), j->sched_class()};
    auto stages = j->decompose(ctx);
    // Pass a null-ish Gpu& — ScaffoldStage doesn't dereference.
    Gpu* g = reinterpret_cast<Gpu*>(0x1);
    for (auto& s : stages) {
        EXPECT(s->expected_vram_cost(*g) > 0);
    }
}

}  // namespace

int main() {
    test_sdxl_decompose_base();
    test_sdxl_decompose_hires();
    test_zimage_decompose();
    test_flux2_decompose();
    test_each_stage_has_expected_vram_cost();

    PipelineRegistry::reset_for_tests();

    if (failures == 0) {
        std::printf("test_v2_pipelines: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_v2_pipelines: %d failure(s)\n", failures);
    return 1;
}
