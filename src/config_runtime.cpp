#include "foxburrow/config.hpp"
#include "foxburrow/file_publish.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/gpu_class.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/model_registry.hpp"
#include "foxburrow/ready_inventory.hpp"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <sys/file.h>

#include <cctype>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace foxburrow {

void apply_gpu_model_gates(
    GpuConfig& g, const ModelRegistry& registry,
    const ReadyInventory& inventory, bool warn)
{
    const ModelGroups& groups = inventory.groups;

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
    // (And only when no file that may be H3's is still being read: an H3 file being hashed is this
    // burrow's, and a job that comes before it is ready is refused at intake like any unready file's.
    // A LoRA or a checkpoint being hashed is no such file. "Installed" is the inventory's word: a
    // DiT whose text encoder or VAEs are not there is not listed.)
    if (g.capabilities_derived.count(Capability::of(ModelFamily::MinimaxH3))
        && registry.discovery_complete()
        && !inventory.reading(ModelFamily::MinimaxH3)
        && !inventory.lists(ModelFamily::MinimaxH3)) {
        g.capabilities_derived.erase(Capability::of(ModelFamily::MinimaxH3));
        if (warn) {
            spdlog::info("gpu '{}': not advertising 'h3' — the op-set allows it but "
                         "no MiniMax-H3 DiT with its parts is installed ([dirs] h3)", g.name);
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
    // nothing to encode. By what the burrow HAS on disk (the registry's units, known
    // from the moment it starts), not by what is hashed yet: one still being hashed
    // is this burrow's embedder, and a job that comes before it is ready is refused
    // at intake like any unready file's. (Which of the two a burrow has is the bot's
    // to read: job kinds embed and text_embed, groups "embedders" and "text_embedders".)
    if (g.capabilities_derived.count(kCapEmbed)) {
        const bool any_tower = !registry.unit_names(ModelKind::VisionEmbedder).empty();
        const bool any_text = !registry.unit_names(ModelKind::TextEmbedder).empty();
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

void hold_card(int device_index) {
    static std::mutex mu;
    static auto& held = *new std::map<int, FileLock>;   // (never destroyed: held until the process ends)
    std::lock_guard lock(mu);
    if (held.contains(device_index)) return;
    const auto uuid = cuda_device_uuid(device_index);   // (no context: cudaGetDeviceProperties)
    const std::filesystem::path path = "/dev/shm/foxburrow-card-" + uuid + ".lock";
    FileLock card(path, LOCK_EX | LOCK_NB);
    if (!card.held()) {
        if (card.error() != EWOULDBLOCK)
            throw std::runtime_error("cuda:" + std::to_string(device_index) + " (" + uuid + "): cannot lock " +
                                     path.string() + ": " + std::strerror(card.error()));
        std::string who = "another process";
        if (const int pid = card.holder(); pid > 0) {
            std::string cmd;
            std::ifstream cmdline("/proc/" + std::to_string(pid) + "/cmdline");
            std::getline(cmdline, cmd, '\0');
            who = "pid " + std::to_string(pid) + (cmd.empty() ? "" : " (" + cmd + ")");
        }
        throw std::runtime_error("cuda:" + std::to_string(device_index) + " (" + uuid + ") is held by " + who +
                                 ": one process per card, so no context and no carve here (" + path.string() + ")");
    }
    held.emplace(device_index, std::move(card));
}

}  // namespace foxburrow
