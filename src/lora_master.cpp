#include "foxburrow/lora_master.hpp"
#include "foxburrow/component_model.hpp"   // capture_file_to_host

#include "foxburrow/model_family.hpp"
#include "foxburrow/model_loader_gate.hpp"
#include "foxburrow/stage_bus.hpp"    // ComponentLoadScope — per-LoRA LOAD_LORA row
#include "foxburrow/stage_kind.hpp"

#include <spdlog/spdlog.h>

#include <chrono>

namespace foxburrow {

std::shared_ptr<const Weights> lora_master(const std::filesystem::path& path,
                                           const std::string& family_str,
                                           const std::string& name) {
    // The full digest is cached by file version; the same verified bytes
    // share a master regardless of path or display name.
    const auto identity = file_content_identity(path);
    ContentKey key;
    key.ref  = ModelRef{family_from_string(family_str.c_str()), ModelSubkind::Lora,
                        path.filename().string()};
    key.hash = payload_hash_of(identity.sha256 + ":lora");

    auto& pool = ModelCache::system().pool_for(key.type());
    auto base = pool.get_or_produce(key, [&]() -> std::shared_ptr<ModelBase> {
        // THE ONLY READ. Gated like every other cold file read; the file is a
        // local here and dies before this lambda returns -- the master owns
        // its bytes (capture_file_to_host clones every tensor).
        const auto t0 = std::chrono::steady_clock::now();
        // A real LOAD_LORA queue_stages row per LoRA FILE READ (model = the single lora name),
        // with its measured duration — the info line below was the only trace of this work, and
        // during a bake it billed into whatever stage resolved the stack. No-op off-stage.
        ComponentLoadScope load_scope(StageKind::LOAD_LORA, name);
        auto gate = model_loader_gate().acquire();
        identity.require_current();
        auto f = SafetensorsFile::open(path, identity.version);
        Weights bag = capture_file_to_host(*f, "", "lora:" + name, torch::kBFloat16);
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        spdlog::info("[lora] '{}' read into RAM: {:.0f} MiB in {:.0f} ms (pool '{}')",
                     name, bag.bytes() / (1024.0 * 1024.0), ms, key.type().name());
        return std::make_shared<LoraMasterModel>(key, name, std::move(bag));
    });
    auto m = std::dynamic_pointer_cast<LoraMasterModel>(base);
    if (!m) throw std::runtime_error("lora_master: key collision on " + key.describe());
    m->touch();
    return m->bag();
}

}  // namespace foxburrow
