#include "foxburrow/models/aux_models.hpp"

#include "foxburrow/bgremover_cache.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/job.hpp"            // dispatcher_for_generate
#include "foxburrow/models.hpp"
#include "foxburrow/tagger_cache.hpp"
#include "foxburrow/vlm_model.hpp"

#include <spdlog/spdlog.h>

#include <cctype>
#include <system_error>

namespace foxburrow {

namespace {

std::size_t file_size_or_zero(const std::filesystem::path& p) {
    std::error_code ec;
    auto sz = std::filesystem::file_size(p, ec);
    return ec ? 0 : sz;
}

std::size_t fp16_weight_size(const std::filesystem::path& p,
                             c10::ScalarType dtype) {
    auto sz = file_size_or_zero(p);
    // Adapter heuristic: most safetensors / .pth on disk are fp16/bf16
    // or fp32. We can't tell without parsing the header here. The
    // pessimistic upper bound: assume disk == on-device for fp32 dtype,
    // half it for bf16/fp16. The future native impls will read the
    // header for an honest sum.
    if (dtype == c10::ScalarType::Float) return sz;
    return sz / 2;
}

// Path resolution helper. Each cache exposes its dirs() via
// set_dirs/dirs but discovery is internal; the available_names() list
// is the only public introspection. We scan dirs ourselves to find
// the file backing a given label.
std::filesystem::path resolve_in_dirs(
    const std::vector<std::filesystem::path>& dirs,
    const std::string& label)
{
    for (const auto& root : dirs) {
        // Direct file match: <root>/<label>.safetensors or .pth
        for (const auto* ext : {".safetensors", ".pth"}) {
            auto direct = root / (label + ext);
            std::error_code ec;
            if (std::filesystem::exists(direct, ec)) return direct;
        }
        // Subdir layout: <root>/<label>/<anything>.safetensors
        auto subdir = root / label;
        std::error_code ec;
        if (std::filesystem::is_directory(subdir, ec)) {
            for (const auto& entry :
                 std::filesystem::directory_iterator(subdir, ec)) {
                if (entry.is_regular_file()) {
                    auto e = entry.path().extension().string();
                    if (e == ".safetensors" || e == ".pth") return entry.path();
                }
            }
        }
    }
    return {};
}

}  // namespace

// =========================================================================
// TaggerModel
// =========================================================================

TaggerModel::TaggerModel(ModelRef ref, std::filesystem::path path)
    : Model(std::move(ref), std::move(path)) {}

std::size_t TaggerModel::vram_cost_weights(const Gpu&, c10::ScalarType dtype) const {
    return fp16_weight_size(path(), dtype);
}

std::size_t TaggerModel::host_pinned_cost() const {
    return file_size_or_zero(path());
}

void TaggerModel::load_to(Gpu& g, c10::ScalarType dtype) {
    global_tagger_cache().get(label(), g.device(), dtype);
    note_load();
}

void TaggerModel::unload_from(Gpu& g) {
    // Tagger residency is released through the VRAMRegistry (reserve_aux
    // eviction), not a per-model unload. The per-name unload arrives with
    // the native impl in Step 1.C.
    (void)g;
    note_unload();
}

bool TaggerModel::resident_on(const Gpu& g) const {
    // TaggerCache lacks a public has() method; surface from
    // bytes_on_device as a proxy.
    return global_tagger_cache().bytes_on_device(g.device()) > 0;
}

void TaggerModel::register_factory() {
    Models::instance().register_factory(
        ModelSubkind::Tagger,
        [](const ModelRef& ref) -> std::shared_ptr<Model> {
            auto path = resolve_in_dirs(global_tagger_cache().dirs(), ref.label);
            if (path.empty()) {
                spdlog::debug("TaggerModel: no on-disk match for '{}'", ref.label);
                return nullptr;
            }
            return std::make_shared<TaggerModel>(ref, std::move(path));
        });
}

// =========================================================================
// BgremoverModel
// =========================================================================

BgremoverModel::BgremoverModel(ModelRef ref, std::filesystem::path path)
    : Model(std::move(ref), std::move(path)) {}

std::size_t BgremoverModel::vram_cost_weights(const Gpu&, c10::ScalarType dtype) const {
    return fp16_weight_size(path(), dtype);
}

std::size_t BgremoverModel::host_pinned_cost() const {
    return file_size_or_zero(path());
}

void BgremoverModel::load_to(Gpu& g, c10::ScalarType dtype) {
    global_bgremover_cache().get(label(), g.device(), dtype);
    note_load();
}

void BgremoverModel::unload_from(Gpu& g) {
    (void)g;
    note_unload();
}

bool BgremoverModel::resident_on(const Gpu& g) const {
    return global_bgremover_cache().bytes_on_device(g.device()) > 0;
}

void BgremoverModel::register_factory() {
    Models::instance().register_factory(
        ModelSubkind::Bgremover,
        [](const ModelRef& ref) -> std::shared_ptr<Model> {
            auto path = resolve_in_dirs(global_bgremover_cache().dirs(), ref.label);
            if (path.empty()) {
                spdlog::debug("BgremoverModel: no on-disk match for '{}'",
                              ref.label);
                return nullptr;
            }
            return std::make_shared<BgremoverModel>(ref, std::move(path));
        });
}

// =========================================================================
// VlmModel — JoyCaption (only model name supported today)
// =========================================================================

VlmModel::VlmModel(ModelRef ref, std::filesystem::path path)
    : Model(std::move(ref), std::move(path)) {}

std::size_t VlmModel::vram_cost_weights(const Gpu&, c10::ScalarType /*dtype*/) const {
    // JoyCaption is NF4-quantised — disk size is a reasonable upper
    // bound for VRAM since NF4 unpacks to 4 bits/weight + scales.
    return file_size_or_zero(path());
}

std::size_t VlmModel::host_pinned_cost() const {
    return file_size_or_zero(path());
}

void VlmModel::load_to(Gpu& g, c10::ScalarType /*dtype*/) {
    if (auto* disp = dispatcher_for_generate()) {
        disp->vlm_cache().get_or_load(
            disp->vlm_key(disp->vlm_dir(), label(), g.device()),
            disp->make_vlm_loader(g.device(), label()));
    }
    note_load();
}

void VlmModel::unload_from(Gpu& g) {
    (void)g;
    note_unload();
}

bool VlmModel::resident_on(const Gpu& g) const {
    auto* disp = dispatcher_for_generate();
    if (!disp) return false;
    return disp->vlm_cache().get_if_present(
               disp->vlm_key(disp->vlm_dir(), label(), g.device())) != nullptr;
}

void VlmModel::register_factory() {
    Models::instance().register_factory(
        ModelSubkind::JoyCapLlama3,  // JoyCaption is a stack; use the head as the key
        [](const ModelRef& ref) -> std::shared_ptr<Model> {
            auto* disp = dispatcher_for_generate();
            if (!disp) return nullptr;
            auto dir = disp->vlm_dir();
            if (dir.empty()) return nullptr;
            // Qwen2.5-VL models live in a `vlm_dir/<label>` subdirectory; the
            // legacy JoyCaption stack lives in vlm_dir itself. The directory is
            // the path identity — VLM is multi-file.
            std::string lc = ref.label;
            for (auto& ch : lc) ch = (char)std::tolower((unsigned char)ch);
            const bool is_qwen = lc.find("qwen") != std::string::npos;
            return std::make_shared<VlmModel>(ref, is_qwen ? (dir / ref.label) : dir);
        });
}

// =========================================================================
// Registration
// =========================================================================

void register_all_aux_model_factories() {
    TaggerModel::register_factory();
    BgremoverModel::register_factory();
    VlmModel::register_factory();
}

}  // namespace foxburrow
