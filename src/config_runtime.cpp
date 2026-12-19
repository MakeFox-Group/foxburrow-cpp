#include "foxburrow/config.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/gpu_class.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/model_registry.hpp"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <cctype>
#include <sstream>
#include <stdexcept>

namespace foxburrow {

ModelGroups
model_groups_for(const ModelRegistry& registry) {
    ModelGroups out;
    // Walk discovered checkpoints by kind.
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::SDXLCheckpoint)) {
        out[ModelGroup::checkpoints_of(ModelFamily::SDXL)].insert(e.name);
        // Sub-component aliases. Listing the checkpoint label covers all
        // sub-components implicitly (see gpu_allows_model below), so
        // sdxl_checkpoints expansion only needs the bare label.
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::SD15Checkpoint)) {
        out[ModelGroup::checkpoints_of(ModelFamily::SD15)].insert(e.name);
    }
    // Z-Image components (one entry per ModelKind: DiT, VAE, TextEncoder).
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::ZImageDiT)) {
        out[ModelGroup::components_of(ModelFamily::ZImage)].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::ZImageVAE)) {
        out[ModelGroup::components_of(ModelFamily::ZImage)].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::ZImageTextEncoder)) {
        out[ModelGroup::components_of(ModelFamily::ZImage)].insert(e.name);
    }
    // Flux2 components (klein-9b-kv: DiT + BFL AE + Qwen3-8B).
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::Flux2DiT)) {
        out[ModelGroup::components_of(ModelFamily::Flux2)].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::Flux2VAE)) {
        out[ModelGroup::components_of(ModelFamily::Flux2)].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::Flux2TextEncoder)) {
        out[ModelGroup::components_of(ModelFamily::Flux2)].insert(e.name);
    }
    // Anima components (Cosmos-Predict2-2B: DiT + Qwen-Image VAE + Qwen3-0.6B).
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::AnimaDiT)) {
        out[ModelGroup::components_of(ModelFamily::Anima)].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::AnimaVAE)) {
        out[ModelGroup::components_of(ModelFamily::Anima)].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::AnimaTextEncoder)) {
        out[ModelGroup::components_of(ModelFamily::Anima)].insert(e.name);
    }
    // LTX-2.3 components (DiT + Gemma 3 12B + text projection + TAE). The DiT
    // goes in FIRST because the bot picks FirstOrDefault() from this set as the
    // checkpoint name to request.
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::LtxDiT)) {
        out[ModelGroup::components_of(ModelFamily::LTX)].insert(e.name);
        // ...and again under a DiT-only key. The bot names ONE checkpoint per
        // video job and takes the first element of the set it is given; these
        // sets are sorted, so a mixed bag would hand it "gemma_3_12B_it_..."
        // (which sorts before "ltx-2.3-...") as the checkpoint to generate with.
        out[ModelGroup::checkpoints_of(ModelFamily::LTX)].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::LtxTextEncoder)) {
        out[ModelGroup::components_of(ModelFamily::LTX)].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::LtxTextProjection)) {
        out[ModelGroup::components_of(ModelFamily::LTX)].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::LtxTAE)) {
        out[ModelGroup::components_of(ModelFamily::LTX)].insert(e.name);
    }
    // MiniMax-H3 components. Same DiT-first rule as LTX: the bot takes the first
    // element of a sorted set as the checkpoint to request, so the DiT gets its
    // own key or a text-encoder name would win the sort.
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::H3DiT)) {
        out[ModelGroup::components_of(ModelFamily::MinimaxH3)].insert(e.name);
        out[ModelGroup::checkpoints_of(ModelFamily::MinimaxH3)].insert(e.name);
    }
    for (auto k : {ModelKind::H3TextEncoder, ModelKind::H3VideoVAE, ModelKind::H3AudioVAE}) {
        for (const auto& e : registry.list_checkpoints_of_kind(k))
            out[ModelGroup::components_of(ModelFamily::MinimaxH3)].insert(e.name);
    }
    // LoRAs come from list_loras_of_arch, NOT list_checkpoints_of_kind: the
    // latter walks ckpt_by_lname_, and a LoRA is never in that map (scan_directory
    // routes kind==LoRA to lora_by_lname_, and process_entry erases the checkpoint
    // entry when it reclassifies). Asking for ModelKind::LoRA there always returned
    // nothing, so `out[kGroupLoras]` was never created — expand_into then kept the
    // literal token and warned "not a known model or group", which made
    // `deny_models = loras` deny nothing and `allow_models = loras` deny EVERYTHING.
    // conf/foxburrow.ini.example ships both spellings.
    // Identities, not entries: a full ModelEntry carries the file's metadata
    // JSON, and copying that for 37k LoRAs to read one name each cost seconds.
    for (const auto& e : registry.list_lora_identities_of_arch(std::nullopt)) {
        out[kGroupLoras].insert(e.name);
    }
    // Private LoRAs are in no listing, but a card's gate covers them like any
    // other LoRA: `allow_models = loras` must not refuse one, nor
    // `deny_models = loras` let one through.
    for (auto& name : registry.private_loras().names) {
        out[kGroupLoras].insert(std::move(name));
    }
    // Cache-discovered models (upscalers/taggers/bgremovers/
    // standalone_vaes) live in their own caches and directories, not in the
    // ModelRegistry, so this function cannot see them. They arrive through
    // finalize_gpu_model_gates()'s `extra_groups` argument, which
    // Dispatcher::finalize_model_gates() fills from the global caches and the
    // configured vaes dir. Do NOT reach for the global caches here: this
    // function takes only a registry precisely so it stays testable and
    // side-effect-free.
    return out;
}


ModelGroups model_gate_groups(
    const ModelRegistry& registry,
    const ModelGroups& extra_groups)
{
    auto groups = model_groups_for(registry);
    // Fold in the non-registry rosters (upscalers/taggers/bgremovers/
    // standalone_vaes). Merge rather than assign: a name discovered by both
    // sources should not drop half its members.
    for (const auto& [name, members] : extra_groups) {
        groups[name].insert(members.begin(), members.end());
    }
    return groups;
}

void finalize_gpu_model_gates(
    GpuConfig& g, const ModelRegistry& registry,
    const ModelGroups& extra_groups,
    bool warn)
{
    apply_gpu_model_gates(g, registry, model_gate_groups(registry, extra_groups), warn);
}

void apply_gpu_model_gates(
    GpuConfig& g, const ModelRegistry& registry,
    const ModelGroups& groups, bool warn)
{

    // DO NOT ADVERTISE AN ENGINE WHOSE WEIGHTS ARE NOT INSTALLED.
    //
    // capabilities_derived is built from OPS alone, which is right for families
    // that share an op-set — but it means any burrow able to run the LTX leaf set
    // plus vae_encode advertises "h3" whether or not it has a single H3 file. The
    // bot then routes an H3 job there on the strength of the capability, and the
    // claim fails with model_not_ready after the job has already been queued,
    // charged and shown to the user.
    //
    // That is not hypothetical: every LTX burrow in the fleet satisfies the H3
    // op-set, and only one of them has the 34 GiB of H3 weights.
    //
    // Scoped to h3 DELIBERATELY. The same argument applies to ltx and wan, but
    // retro-fitting it to them is a behavioural change to families that are
    // serving traffic right now, and it belongs in its own change with its own
    // verification rather than riding along with a new engine.
    // RESTORE FROM THE OP-DERIVED CAPTURE FIRST. This function runs repeatedly —
    // at startup and again on every registry settle — and the subtraction below
    // is destructive. Recomputing from a pristine copy is what makes it
    // idempotent, and is the only reason a capability erased during the initial
    // scan can come back once the registry has actually classified its files.
    //
    // Without it the first call decided permanently: a finalize landing mid-scan
    // saw no H3 DiT, erased "h3", and left a card whose deny_capabilities removes
    // everything else advertising caps={} — no lanes, and the bot terminalizing
    // every H3 job with "no available worker can run h3 generation".
    if (!g.caps_raw_captured) {
        g.capabilities_op_derived = g.capabilities_derived;
        g.caps_raw_captured = true;
    } else {
        g.capabilities_derived = g.capabilities_op_derived;
    }

    // ONLY ONCE THE REGISTRY CAN ANSWER. Discovery runs in the background and
    // this function runs before it has reached [dirs] h3; an empty answer then
    // means "not looked yet", not "not installed". Erasing on it handed a bot
    // that connected in that window a welcome without h3 -- and a bot only
    // reads capabilities from welcome, so the verdict outlived the scan. Until
    // the walk is whole the op-derived set stands; the settle that follows
    // the walk re-runs this with a registry that knows.
    if (g.capabilities_derived.count(Capability::of(ModelFamily::MinimaxH3))
        && registry.discovery_complete()
        && registry.list_checkpoints_of_kind(ModelKind::H3DiT).empty()) {
        g.capabilities_derived.erase(Capability::of(ModelFamily::MinimaxH3));
        if (warn) {
            spdlog::info("gpu '{}': not advertising 'h3' — the op-set allows it but "
                         "no MiniMax-H3 DiT is installed ([dirs] h3)", g.name);
        }
    }
    // MOSS NEEDS sm_89. Its INT8 linears run the hand-written s8 GEMM
    // (int8_convrot.hpp, Int8Gemm::HandWritten), which has no path on an older
    // card: a MOSS stage planned there fails ("needs an sm_89 or newer card"),
    // every time, and nothing would stop the bot routing the next one to it.
    // Not advertised there, and gpu_allows_op refuses its stages (the raw deny
    // list, as an operator's own `deny_capabilities = moss` would).
    if (g.capabilities_derived.count(Capability::of(ModelFamily::Moss))
        || g.capabilities_derived.count(Capability::hires_of(ModelFamily::Moss))) {
        const auto cards = Gpus::initialised() ? Gpus::instance().all() : std::vector<Gpu*>{};
        for (const auto* card : cards) {
            if (!card || card->uuid() != g.uuid) continue;
            const auto cls = GpuClass::of(*card);
            if (cls.cc() >= 89) break;
            g.capabilities_derived.erase(Capability::of(ModelFamily::Moss));
            g.capabilities_derived.erase(Capability::hires_of(ModelFamily::Moss));
            g.deny_capabilities.insert(Capability::of(ModelFamily::Moss));
            if (warn)
                spdlog::info("gpu '{}': not advertising 'moss' — its INT8 GEMM needs sm_89 and this card is sm_{}",
                             g.name, cls.cc());
            break;
        }
    }
    // EMBED likewise: no vision tower and no text embedder ([dirs] embedders),
    // nothing to encode. The roster is a directory listing, complete when this
    // runs. (Which of the two a burrow has is the bot's to read: job kinds
    // embed and text_embed, groups "embedders" and "text_embedders".)
    if (g.capabilities_derived.count(kCapEmbed)) {
        const auto towers = groups.find(kGroupEmbedders);
        const auto texts = groups.find(kGroupTextEmbedders);
        const bool any_tower = towers != groups.end() && !towers->second.empty();
        const bool any_text = texts != groups.end() && !texts->second.empty();
        if (!any_tower && !any_text) {
            g.capabilities_derived.erase(kCapEmbed);
            if (warn) {
                spdlog::info("gpu '{}': not advertising 'embed' — no vision tower or text embedder is "
                             "installed ([dirs] embedders)", g.name);
            }
        } else if (warn && !any_tower) {
            spdlog::info("gpu '{}': 'embed' for text only — no vision tower is installed ([dirs] embedders)", g.name);
        } else if (warn && !any_text) {
            spdlog::info("gpu '{}': 'embed' for images only — no text embedder is installed ([dirs] embedders)", g.name);
        }
    }
    // Expansion is destructive, so it must always run against the ORIGINAL
    // tokens. Capture them once; every later refresh re-expands from the
    // capture rather than from the previous expansion's output.
    if (!g.models_raw_captured) {
        g.allow_models_raw    = g.allow_models;
        g.deny_models_raw     = g.deny_models;
        g.models_raw_captured = true;
    }
    auto expand_into = [&](std::set<std::string>& s,
                           const std::set<std::string>& raw,
                           const char* which) {
        std::set<std::string> expanded;
        // (a token is a group's word, or a model's own name; the words are the
        // file's, exact as they always were)
        auto group_of = [&](const std::string& token) {
            const auto group = model_group_from_wire(token);
            return group ? groups.find(*group) : groups.end();
        };
        for (const auto& tok : raw) {
            auto git = group_of(tok);
            if (git != groups.end()) {
                for (const auto& m : git->second) expanded.insert(m);
                continue;
            }
            // Bare label — accept verbatim. Validation against the
            // upscaler/tagger/bgremover caches happens at startup
            // when those entries are walked; spurious labels just don't
            // match anything (warned, not errored — the operator might
            // not have been discovered yet but could appear at runtime
            // via dir scan refresh).
            expanded.insert(tok);
        }
        s = std::move(expanded);
        // Sanity warning: any literal entry that doesn't match a
        // known group AND doesn't appear in the registry's flat name
        // lists is probably a typo.
        //
        // Only warned when `warn` is set, i.e. once the registry has settled.
        // The first expansion runs before any file has been hashed, so on a box
        // with no .fpcache EVERY entry is still Pending and every real token
        // would be reported as unknown.
        //
        // The literal TOKENS, not the expansion: a group's members came from
        // the catalog and need no check. Walking the expansion looked up each
        // of 37k LoRA names (a full entry copy apiece) on every settle, and
        // flagged every upscaler/tagger member as unknown to the registry.
        if (!warn) return;
        for (const auto& m : raw) {
            if (group_of(m) != groups.end()) continue;
            // Kept in the expansion as a literal that matches nothing: an
            // allow list of only `vlms` must still allow nothing.
            if (retired_config_name(m, "[GPU-" + g.uuid + "] " + which)) continue;
            const auto dot = m.find('.');
            const std::string base = (dot != std::string::npos)
                ? m.substr(0, dot) : m;
            const bool known =
                registry.find_checkpoint(base).has_value()
                || registry.find_lora(base).has_value();
            if (!known) {
                spdlog::warn("[GPU-{}] {}: '{}' is not a known model or group (or its file is not ready yet)",
                             g.uuid, which, m);
            }
        }
    };
    expand_into(g.allow_models, g.allow_models_raw, "allow_models");
    expand_into(g.deny_models,  g.deny_models_raw,  "deny_models");
}


// ---------------------------------------------------------------------------
// CUDA UUID lookup. Format the 16 raw bytes the same way nvidia-smi -L does:
//   GPU-XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX
// ---------------------------------------------------------------------------

std::string cuda_device_uuid(int device_index) {
    // CUDA 13 removed the standalone `cudaDeviceGetUuid` runtime call; the
    // canonical 16-byte UUID still lives in cudaDeviceProp::uuid.
    cudaDeviceProp prop{};
    auto err = cudaGetDeviceProperties(&prop, device_index);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaGetDeviceProperties: ") +
                                 cudaGetErrorString(err));
    }
    const cudaUUID_t& u = prop.uuid;
    auto hex2 = [](unsigned char b) {
        static const char* h = "0123456789abcdef";
        std::string s(2, ' ');
        s[0] = h[(b >> 4) & 0xF];
        s[1] = h[b & 0xF];
        return s;
    };
    std::ostringstream os;
    os << "GPU-";
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(u.bytes);
    static const int section_sizes[] = {4, 2, 2, 2, 6};
    int idx = 0;
    for (int si = 0; si < 5; ++si) {
        if (si > 0) os << '-';
        for (int j = 0; j < section_sizes[si]; ++j) {
            os << hex2(bytes[idx++]);
        }
    }
    return os.str();
}


}  // namespace foxburrow
