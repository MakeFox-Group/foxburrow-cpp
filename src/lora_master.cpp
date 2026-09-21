#include "foxburrow/lora_master.hpp"
#include "foxburrow/component_model.hpp"   // capture_file_to_host
#include "foxburrow/lora_keys.hpp"

#include "foxburrow/model_family.hpp"
#include "foxburrow/model_loader_gate.hpp"
#include "foxburrow/stage_bus.hpp"    // ComponentLoadScope — per-LoRA LOAD_LORA row
#include "foxburrow/stage_kind.hpp"

#include <spdlog/spdlog.h>

#include <chrono>

namespace foxburrow {

std::shared_ptr<LoraMasterModel> lora_master_handle(const std::filesystem::path& path,
    const std::string& family_str, const std::string& name, bool cached_only,
    std::optional<FileContentIdentity> verified_source) {
    // The full digest is cached by file version; the same verified bytes
    // share a master regardless of path or display name.
    if (verified_source && !cached_only) verified_source->require_current();
    const auto known = verified_source ? verified_source : cached_only ? known_file_content_identity(path)
                                  : std::optional<FileContentIdentity>{file_content_identity(path)};
    if (!known) return nullptr;
    const auto& identity = *known;
    ContentKey key;
    key.ref  = ModelRef{family_from_string(family_str.c_str()), ModelSubkind::Lora,
                        path.filename().string()};
    key.hash = payload_hash_of(identity.sha256 + ":lora");

    auto& pool = ModelCache::system().pool_for(key.type());
    auto produce = [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
        // THE ONLY READ. Gated like every other cold file read; the file is a
        // local here and dies before this lambda returns -- the master owns
        // its bytes (capture_file_to_host clones every tensor).
        const auto t0 = std::chrono::steady_clock::now();
        // A real LOAD_LORA queue_stages row per LoRA FILE READ (model = the single lora name),
        // with its measured duration — the info line below was the only trace of this work, and
        // during a bake it billed into whatever stage resolved the stack. No-op off-stage.
        ComponentLoadScope load_scope(StageKind::LOAD_LORA, name);
        identity.require_current();
        std::optional<ModelLoaderGate::Token> gate;
        auto f = SafetensorsFile::open_selected(path, {""}, identity.version,
            [&](const SafetensorsFile&, std::size_t bytes) {
                preparation.reserve(bytes);
                auto storage = preparation.storage(bytes);
                gate.emplace(model_loader_gate().acquire());
                return storage;
            });
        gate.reset();
        Weights bag = capture_file_to_host(*f, "", "lora:" + name, torch::kBFloat16);
        // ComfyUI-native SD-family keys -> kohya, once, here. Every applier and
        // baker downstream then sees the one convention the registry classified
        // the file under (the same function decides both). SD-family pools
        // only: those roots mean nothing to any other family, and a future
        // caller must not have its keys rewritten by accident.
        if (family_str == "sdxl" || family_str == "sd15")
            bag.rename_keys([](const std::string& key) { return comfy_lora_key_to_kohya(key); });
        // A later cached-only scheduler lookup must never start this RAM walk.
        (void)bag.content_payload();
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        spdlog::info("[lora] '{}' read into RAM: {:.0f} MiB in {:.0f} ms (pool '{}')",
                     name, bag.bytes() / (1024.0 * 1024.0), ms, key.type().name());
        return std::make_shared<LoraMasterModel>(key, name, std::move(bag));
    };
    auto base = cached_only ? pool.get(key) : pool.get_or_prepare(key, produce);
    if (!base) return nullptr;
    auto m = std::dynamic_pointer_cast<LoraMasterModel>(base);
    if (!m) throw std::runtime_error("lora_master: key collision on " + key.describe());
    m->touch();
    return m;
}

std::shared_ptr<const Weights> lora_master(const std::filesystem::path& path,
    const std::string& family_str, const std::string& name) {
    return lora_master_handle(path, family_str, name)->bag();
}

}  // namespace foxburrow
