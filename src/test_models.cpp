// test_models — covers ModelRef equality/hash, Models singleton
// init/reset, factory registration + dispatch, resolve caching, and
// graceful nullptr on unknown refs. Does not exercise concrete
// subclasses' load_to() — that needs CUDA + real files; those are
// covered by integration smoke tests (curl /api/v1/jobs/upscale).

#include "foxburrow/model.hpp"
#include "foxburrow/models.hpp"

#include <cstdio>
#include <filesystem>
#include <memory>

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

// Minimal in-memory subclass for testing the contract without files
// or CUDA.
class FakeModel : public foxburrow::Model {
public:
    FakeModel(foxburrow::ModelRef r, std::filesystem::path p,
              std::size_t weight_bytes, std::size_t pinned_bytes)
        : Model(std::move(r), std::move(p)),
          weight_bytes_(weight_bytes), pinned_bytes_(pinned_bytes) {}

    std::size_t vram_cost_weights(const foxburrow::Gpu&,
                                  c10::ScalarType) const override {
        return weight_bytes_;
    }
    std::size_t host_pinned_cost() const override { return pinned_bytes_; }
    void load_to(foxburrow::Gpu&, c10::ScalarType) override {
        note_load();
        resident_ = true;
    }
    void unload_from(foxburrow::Gpu&) override {
        note_unload();
        resident_ = false;
    }
    bool resident_on(const foxburrow::Gpu&) const override { return resident_; }

private:
    std::size_t weight_bytes_, pinned_bytes_;
    bool resident_ = false;
};

void test_model_ref_equality_and_hash() {
    foxburrow::ModelRef a{foxburrow::ModelFamily::SDXL,
                          foxburrow::ModelSubkind::SdxlVae, "ckpt_a"};
    foxburrow::ModelRef b{foxburrow::ModelFamily::SDXL,
                          foxburrow::ModelSubkind::SdxlVae, "ckpt_a"};
    foxburrow::ModelRef c{foxburrow::ModelFamily::SDXL,
                          foxburrow::ModelSubkind::SdxlUnet, "ckpt_a"};
    EXPECT(a == b);
    EXPECT(!(a == c));
    EXPECT(foxburrow::ModelRefHash{}(a) == foxburrow::ModelRefHash{}(b));
}

void test_models_singleton_lifecycle() {
    foxburrow::Models::reset_for_tests();
    auto& m1 = foxburrow::Models::instance();
    auto& m2 = foxburrow::Models::instance();
    EXPECT(&m1 == &m2);
}

void test_resolve_returns_nullptr_for_unregistered() {
    foxburrow::Models::reset_for_tests();
    auto& m = foxburrow::Models::instance();
    auto r = m.resolve({foxburrow::ModelFamily::SDXL,
                        foxburrow::ModelSubkind::SdxlUnet, "no_such"});
    EXPECT(r == nullptr);
}

void test_factory_registration_and_resolve() {
    foxburrow::Models::reset_for_tests();
    auto& m = foxburrow::Models::instance();

    int factory_calls = 0;
    m.register_factory(
        foxburrow::ModelSubkind::Upscaler,
        [&](const foxburrow::ModelRef& ref) -> std::shared_ptr<foxburrow::Model> {
            ++factory_calls;
            return std::make_shared<FakeModel>(ref, "/tmp/fake.pth",
                                               12345, 67890);
        });

    foxburrow::ModelRef ref{foxburrow::ModelFamily::Unknown,
                            foxburrow::ModelSubkind::Upscaler, "fake_x2"};

    auto a = m.resolve(ref);
    EXPECT(a != nullptr);
    EXPECT(a->label() == "fake_x2");
    EXPECT(a->subkind() == foxburrow::ModelSubkind::Upscaler);
    EXPECT(a->host_pinned_cost() == 67890);

    // Resolve again — should return the SAME shared_ptr (cached).
    auto b = m.resolve(ref);
    EXPECT(a == b);
    EXPECT(factory_calls == 1);
}

void test_resident_refs_lists_cached() {
    foxburrow::Models::reset_for_tests();
    auto& m = foxburrow::Models::instance();
    m.register_factory(
        foxburrow::ModelSubkind::Upscaler,
        [](const foxburrow::ModelRef& ref) {
            return std::make_shared<FakeModel>(ref, "/tmp/x", 1, 1);
        });
    m.resolve({foxburrow::ModelFamily::Unknown,
               foxburrow::ModelSubkind::Upscaler, "a"});
    m.resolve({foxburrow::ModelFamily::Unknown,
               foxburrow::ModelSubkind::Upscaler, "b"});
    auto refs = m.resident_refs();
    EXPECT(refs.size() == 2);
}

void test_subkind_strings_round_trip() {
    EXPECT(foxburrow::to_string(foxburrow::ModelSubkind::SdxlUnet) == "sdxl_unet");
    EXPECT(foxburrow::to_string(foxburrow::ModelSubkind::Flux2Dit) == "flux2_dit");
    EXPECT(foxburrow::to_string(foxburrow::ModelSubkind::Upscaler) == "upscaler");
}

void test_touch_bumps_access_count() {
    FakeModel m({foxburrow::ModelFamily::Unknown,
                 foxburrow::ModelSubkind::Upscaler, "t"},
                "/tmp/t", 1, 1);
    EXPECT(m.access_count() == 0);
    m.touch();
    m.touch();
    EXPECT(m.access_count() == 2);
}

}  // namespace

int main() {
    test_model_ref_equality_and_hash();
    test_models_singleton_lifecycle();
    test_resolve_returns_nullptr_for_unregistered();
    test_factory_registration_and_resolve();
    test_resident_refs_lists_cached();
    test_subkind_strings_round_trip();
    test_touch_bumps_access_count();

    if (failures == 0) {
        std::printf("test_models: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_models: %d failure(s)\n", failures);
    return 1;
}
