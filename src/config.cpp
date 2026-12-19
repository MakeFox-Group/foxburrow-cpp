#include <sstream>
#include <cstring>
#include "foxburrow/ascii_case.hpp"
#include "foxburrow/config.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <fstream>
#include <exception>
#include <mutex>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace foxburrow {

// The VLM captioner was removed (2026-10-16). Its INI names are RETIRED, not
// unknown: every fleet INI written before the removal names `vlm` somewhere
// (deny_capabilities, a [cache-N] types list, [dirs] vlm), and none of those
// lines may stop a burrow booting. Each is ignored with a warning naming the
// line to delete.
bool retired_config_name(const std::string& token, const std::string& where) {
    if (token != "vlm" && token != "vlms" && token != "vlm_caption" && token != "caption")
        return false;
    spdlog::warn("config: {} names '{}', which belonged to the removed VLM captioner; "
                 "ignored -- delete it from the INI", where, token);
    return true;
}

// ---------------------------------------------------------------------------
// Canonical operator tags + group expansions.
// ---------------------------------------------------------------------------

const std::set<std::string>& known_op_tags() {
    static const std::set<std::string> tags = {
        // SDXL leaves
        "clip_l_encode", "clip_g_encode",
        "unet_sample",
        "vae_encode", "vae_decode",
        "esrgan", "bicubic",
        // video leaves (Wan): NVENC H.264 encode of the decoded clip. A leaf of
        // its own because a card can be perfectly able to run a DiT and have no
        // NVENC session available — gating it as vae_encode would conflate the
        // two and silently deny/permit the wrong thing.
        "video_encode",
        // standalone job kinds (these are also leaves — each one IS its
        // whole pipeline today; the operator tag and the job kind match)
        "tag", "bgremove",
        // EMBED: an image's vision encoding for the LLM (LLM_DESIGN §6.1)
        "embed",
        // LoRA training: every GPU stage of a training job gates as this one
        // leaf, whatever it encodes or samples on the way.
        "train_step",
    };
    return tags;
}

const std::map<std::string, std::set<std::string>>& op_groups() {
    static const std::map<std::string, std::set<std::string>> groups = {
        // The "generate" pipeline as a whole
        {"generate",   {"clip_l_encode", "clip_g_encode", "unet_sample",
                        "vae_encode", "vae_decode", "esrgan", "bicubic"}},
        // The Wan video pipeline as a whole (text/image encode, denoise, VAE
        // decode, NVENC). Written out so `allow_ops = video` grants exactly the
        // set a video job needs and nothing else.
        {"video",      {"clip_l_encode", "unet_sample", "vae_encode",
                        "vae_decode", "video_encode"}},
        // /upscale and the upscale half of hires-fix
        {"upscale",    {"esrgan", "bicubic"}},
        // VAE-only convenience
        {"vae",        {"vae_encode", "vae_decode"}},
        // Single-op groups so users can write "tag" / "bgremove" in their
        // ops list and have it Just Work.
        {"tag",        {"tag"}},
        {"bgremove",   {"bgremove"}},
        {"embed",      {"embed"}},
        {"train",      {"train_step"}},
    };
    return groups;
}

namespace {
// Opt-in capabilities: ones a card has only when its section lists them
// (allow_capabilities), never by derivation from its ops.
const CapabilitySet& opt_in_capabilities() {
    static const CapabilitySet caps = training_capabilities();
    return caps;
}
// Whether a card's capabilities hold a training one.
bool trains_any(const CapabilitySet& capabilities) {
    for (const Capability& training : opt_in_capabilities())
        if (capabilities.count(training) > 0) return true;
    return false;
}

// The opt-in capability a training stage requires; none for any other tag.
std::optional<Capability> training_capability_of(const std::string& op_tag) {
    // (a training stage is named "train_<family>_...", for the families the
    // table has a training capability of)
    for (const Capability& training : opt_in_capabilities()) {
        const std::string prefix = "train_" + std::string(family_to_string(training.family)) + "_";
        if (op_tag.rfind(prefix, 0) == 0) return training;
    }
    return std::nullopt;
}

}  // namespace

// Map a STAGE op_tag onto the canonical leaf op it actually executes.
//
// allow_ops/deny_ops are written in the leaf vocabulary (known_op_tags: vae_decode,
// unet_sample, ...) and expand_op_gates REJECTS anything else at startup. But the
// scheduler gates stages by their op_tag — "sdxl_vae_decode_final", "anima_dit_sample"
// — which are a DIFFERENT namespace and never string-match a leaf. The result was that
// per-GPU op gating did nothing at all for the entire stage path:
//   • deny_ops = unet_sample silently did NOT stop sdxl_denoise_base, and
//   • any non-empty allow_ops denied EVERY stage, bricking the card.
// Only atomic job kinds (tag/upscale/bgremove) worked, via main.cpp's kindop
// table. Normalising here fixes both directions for every caller, so no call site can
// bypass it. Returns "" for structural stages (load/bake/init_latent/finalize) that
// execute no gated operator — those stay ungated so a restricted card can still finish
// a DAG it legitimately holds.
std::string canonical_gate_op(const std::string& op_tag) {
    // Identity for the leaf vocabulary — keeps compute_derived_caps' allows({...})
    // probes and any already-canonical caller working unchanged.
    if (known_op_tags().count(op_tag) > 0) return op_tag;
    // BEFORE the substring rules: a training cache stage encodes latents and
    // text, and must never be gated (or allowed) as a generation VAE/CLIP op.
    if (op_tag.rfind("train_", 0) == 0) return "train_step";

    std::string s = op_tag;
    // (an image family's stage is "<family>_...": kImageFamilies, the one list)
    for (const ModelFamily family : kImageFamilies) {
        const std::string fam = std::string(family_to_string(family)) + "_";
        if (s.size() > fam.size() && s.compare(0, fam.size(), fam) == 0) { s = s.substr(fam.size()); break; }
    }
    auto has = [&](const char* needle) { return s.find(needle) != std::string::npos; };

    // ORDER MATTERS: text_encode must be tested before the generic encode/decode
    // fallbacks, or a text-encode stage would be gated as a VAE encode.
    if (has("text_encode") || has("encode_prompt") || has("clip")) return "clip_l_encode";
    // BEFORE the generic encode fallbacks: "ltx_encode_video" contains "encode"
    // and would otherwise be gated as a VAE encode, so deny_ops = vae_encode
    // would kill NVENC and deny_ops = video_encode would do nothing.
    if (has("encode_video") || has("nvenc")) return "video_encode";
    if (has("vae_encode"))  return "vae_encode";
    if (has("vae_decode"))  return "vae_decode";
    if (has("esrgan"))      return "esrgan";
    if (has("bicubic"))     return "bicubic";
    if (has("denoise") || has("dit_sample") || has("unet") || has("sample"))
        return "unet_sample";
    // Family stages that decode/encode pixels without "vae_" in the tag
    // (e.g. *_enhance_source decodes, *_hires_encode encodes).
    if (has("decode"))      return "vae_decode";
    if (has("encode"))      return "vae_encode";
    return {};   // structural / CPU-lane stage — not an operator-gated op
}

bool gpu_allows_op(const GpuConfig& g, const std::string& op_tag) {
    // Stage-level deny first, against the RAW tag.
    if (g.deny_stages.count(op_tag) > 0) return false;

    // Engine prohibitions are explicit policy. Derived whole-job capabilities
    // cannot forbid a permitted stage simply because another stage is absent.
    // (the families this daemon runs: a stage of one is named "<family>_...")
    for (const ModelFamily family : main_lane_generate_families()) {
        const std::string prefix = std::string(family_to_string(family)) + "_";
        if (op_tag.size() > prefix.size() && op_tag.compare(0, prefix.size(), prefix) == 0) {
            if (g.deny_capabilities.count(Capability::of(family))) return false;
            break;
        }
    }

    // TRAINING FENCE — default deny. Training is opt-in per card and per model
    // family: an empty allow_ops allows every leaf op, so without this every
    // card would accept training stages. A card that denies a family's
    // generation may still be allowed to train it; the two are independent.
    if (const auto capability = training_capability_of(op_tag)) {
        if (!g.allow_capabilities.count(*capability)) return false;
        if (g.deny_capabilities.count(*capability)) return false;
    }

    // AUX CAPABILITY FENCE — the same defect as the family fence above, for the
    // capabilities whose stage is a BARE leaf tag rather than a family-prefixed
    // one. The loop above only matches "<family>_*", so `deny_capabilities =
    // bgremove` stopped the card being advertised for bgremove and did nothing
    // to stop a bgremove stage landing on it.
    //
    // MEASURED: with `deny_capabilities = ... bgremove` on the 5090 and the
    // other card budget-starved, a bgremove stage placed on the 5090 anyway,
    // ran 3277 ms, reported success, and returned an ALL-BLACK image (RGB
    // 0,0,0). The same input on the same build produced a correct cutout when
    // it ran where it was allowed. A silently wrong image is the worst possible
    // outcome here -- worse than the job failing -- which is what makes this a
    // fence rather than a preference.
    //
    // Gated on deny_capabilities (the operator's RAW list) rather than
    // capabilities_derived, and that is load-bearing: compute_derived_caps
    // BUILDS the derived set by probing this very function with these exact
    // leaf tags, so consulting the derived set here would ask "is bgremove
    // allowed" while deciding whether bgremove is allowed, and the capability
    // could never derive at all.
    {
        struct AuxCap { const char* leaf; Capability cap; };
        static constexpr AuxCap kAux[] = {
            {"esrgan",      kCapUpscale},
            {"bgremove",    kCapBgRemove},
            {"tag",         kCapTag},
            {"embed",       kCapEmbed},
        };
        for (const auto& a : kAux) {
            if (op_tag != a.leaf) continue;
            if (g.deny_capabilities.count(a.cap) > 0) return false;
            // `tag`/`tags` are inserted from ONE gate but erased as exact
            // words, so an operator who denied only the plural still got the
            // singular. Honour either spelling rather than leaving that
            // asymmetry to bite on the placement path too.
            if (a.cap == kCapTag && g.deny_capabilities.count(kCapTags) > 0)
                return false;
            break;
        }
    }

    const std::string tag = canonical_gate_op(op_tag);
    if (tag.empty()) return true;   // structural stage — never operator-gated
    if (g.deny_ops.count(tag) > 0) return false;
    if (g.allow_ops.empty()) return true;
    return g.allow_ops.count(tag) > 0;
}

bool gpu_allows_model(const GpuConfig& g, const std::string& model_id) {
    auto check = [&](const std::set<std::string>& s) {
        if (s.count(model_id) > 0) return true;
        // Sub-component fallback: a top-level label in the set covers
        // <label>.<subkind>. Strip after the first '.' and re-check.
        const auto dot = model_id.find('.');
        if (dot != std::string::npos) {
            return s.count(model_id.substr(0, dot)) > 0;
        }
        return false;
    };
    if (check(g.deny_models)) return false;
    if (g.allow_models.empty()) return true;
    return check(g.allow_models);
}

int gpu_placement_preference(const GpuConfig& g, const std::string& op_tag,
                            const std::string& engine, const std::string& model_id) {
    int preference = static_cast<int>(g.prefer_stages.count(op_tag))
                   + static_cast<int>(g.prefer_engines.count(engine));
    for (const auto& preferred : g.prefer_models) {
        if (model_id == preferred ||
            (model_id.size() > preferred.size() && model_id.starts_with(preferred)
             && (model_id[preferred.size()] == '.' || model_id[preferred.size()] == '#'))) {
            ++preference;
            break;
        }
    }
    return preference;
}

void expand_op_gates(GpuConfig& g) {
    const auto& groups = op_groups();
    const auto& known  = known_op_tags();
    auto expand_into = [&](std::set<std::string>& s, const char* which) {
        std::set<std::string> expanded;
        bool retired_only = !s.empty();
        for (const auto& tok : s) {
            if (retired_config_name(tok, "[GPU-" + g.uuid + "] " + which)) continue;
            retired_only = false;
            auto git = groups.find(tok);
            if (git != groups.end()) {
                for (const auto& m : git->second) expanded.insert(m);
                continue;
            }
            if (known.count(tok) == 0) {
                throw std::runtime_error(
                    "[GPU-" + g.uuid + "]: " + which + " contains unknown op '"
                    + tok + "' — must be a tag from known_op_tags() or a "
                    "group from op_groups()");
            }
            expanded.insert(tok);
        }
        // An allow list that named only the captioner would come out empty,
        // and an empty allow list means "allow everything". That card was
        // captioner-only; what it runs now is the operator's decision.
        if (retired_only && std::string_view(which) == "allow_ops") {
            throw std::runtime_error(
                "[GPU-" + g.uuid + "]: allow_ops named only the removed VLM captioner, "
                "so this card has nothing left to run -- give it a new allow_ops or "
                "disable it");
        }
        s = std::move(expanded);
    };
    expand_into(g.allow_ops, "allow_ops");
    expand_into(g.deny_ops,  "deny_ops");
}

void compute_derived_caps(GpuConfig& g) {
    g.capabilities_derived.clear();
    auto allows = [&](std::initializer_list<const char*> ops) {
        for (const char* op : ops) {
            if (!gpu_allows_op(g, op)) return false;
        }
        return true;
    };
    if (allows({"clip_l_encode", "clip_g_encode", "unet_sample", "vae_decode"})) {
        g.capabilities_derived.insert(Capability::of(ModelFamily::SDXL));
        g.capabilities_derived.insert(Capability::of(ModelFamily::ZImage));
        // Z-Image hires is a single-pass generate at the upscaled target
        // resolution (no separate ESRGAN+re-denoise pass), so it needs no
        // ops beyond the base Z-Image set — derive it alongside "zimage".
        // Advertised so the bot routes hires jobs here and deny_capabilities
        // can gate it per-card.
        g.capabilities_derived.insert(Capability::hires_of(ModelFamily::ZImage));
        // Flux2 shares the same op-set as Z-Image (text_encode, dit_sample,
        // vae_decode). A worker that runs Z-Image runs Flux2 by default —
        // operators can still deny it explicitly per-GPU.
        g.capabilities_derived.insert(Capability::of(ModelFamily::Flux2));
        // Anima (Cosmos-Predict2-2B) shares the same op-set (text_encode,
        // dit_sample, vae_decode). A worker that runs Z-Image runs Anima by
        // default; deny per-GPU with deny_capabilities = anima.
        g.capabilities_derived.insert(Capability::of(ModelFamily::Anima));
        g.capabilities_derived.insert(Capability::hires_of(ModelFamily::Anima));
        // MOSS-Image: the same op-set (text_encode, dit_sample, vae_decode).
        g.capabilities_derived.insert(Capability::of(ModelFamily::Moss));
        g.capabilities_derived.insert(Capability::hires_of(ModelFamily::Moss));
        if (allows({"vae_encode", "esrgan", "bicubic"})) {
            g.capabilities_derived.insert(Capability::hires_of(ModelFamily::SDXL));
            g.capabilities_derived.insert(Capability::hires_of(ModelFamily::Flux2));
        }
    }
    // LTX-2.3 (video). A video family derives from its OWN leaf probe rather
    // than the SDXL one, and the reason is the NVENC leaf: a card with no
    // encode session, or one the operator has denied video_encode on, could run
    // the DiT and could not run the last stage, so a job placed there wedges at
    // the end with the expensive part already paid for. There is no vae_encode
    // leaf because LTX is text-to-video only here — no image conditioning path
    // exists yet, so demanding it would deny cards that could run every stage
    // this family actually has.
    if (allows({"clip_l_encode", "unet_sample", "vae_decode", "video_encode"})) {
        g.capabilities_derived.insert(Capability::of(ModelFamily::LTX));
    }
    // MiniMax-H3. Needs vae_encode as well as the LTX leaf set: fl2va conditions
    // on PIXEL keyframes, so a card that cannot run the encoder cannot run this
    // family at all — unlike LTX, which is text-to-video here.
    if (allows({"clip_l_encode", "unet_sample", "vae_encode", "vae_decode",
                "video_encode"})) {
        g.capabilities_derived.insert(Capability::of(ModelFamily::MinimaxH3));
    }
    // SD15 is a documented PLACEHOLDER — no SD15Pipeline ships (the dispatcher pipeline factory has only
    // SDXL/ZImage/Flux2; model.hpp: SD15 "not hosted on burrows today"). Deriving the sd15 cap from the
    // op-set advertised a family the daemon can't run, so the bot routed SD15 jobs (e.g. EasyFluffV11.2)
    // here and they failed at the runner with "no pipeline for family sd15". Don't advertise what we
    // can't execute. RE-ENABLE this block when SD15Pipeline lands in the dispatcher factory.
    // if (allows({"clip_l_encode", "unet_sample", "vae_decode"})) {
    //     g.capabilities_derived.insert(Capability::of(ModelFamily::SD15));
    //     if (allows({"vae_encode", "esrgan", "bicubic"})) {
    //         g.capabilities_derived.insert(Capability::hires_of(ModelFamily::SD15));
    //     }
    // }
    if (gpu_allows_op(g, "esrgan"))      g.capabilities_derived.insert(kCapUpscale);
    if (gpu_allows_op(g, "tag"))         g.capabilities_derived.insert(kCapTag);
    if (gpu_allows_op(g, "tag"))         g.capabilities_derived.insert(kCapTags); // legacy plural
    if (gpu_allows_op(g, "bgremove"))    g.capabilities_derived.insert(kCapBgRemove);
    if (gpu_allows_op(g, "embed"))       g.capabilities_derived.insert(kCapEmbed);
    // Opt-in capabilities exist only where the operator listed them.
    for (const Capability& capability : opt_in_capabilities())
        if (g.allow_capabilities.count(capability) && gpu_allows_op(g, "train_step"))
            g.capabilities_derived.insert(capability);
    // A card that trains can train a masked job (mask.source alpha: the masks
    // come with the pictures, in their alpha channel; the burrow makes none).
    // Advertised, so that a bot sends a masked job only to a burrow whose
    // build knows masks, and never to an older one that would train the job
    // unmasked.
    if (trains_any(g.capabilities_derived))
        g.capabilities_derived.insert(kCapTrainMask);

    // Hard-deny pass: subtract anything explicitly blacklisted. Used to
    // keep a card off a specific family (e.g. block flux2 on the smaller
    // card while still letting it run sdxl, which shares the same ops).
    for (const auto& cap : g.deny_capabilities) {
        g.capabilities_derived.erase(cap);
    }
    // A "<fam>_hires" capability is meaningless without its base family — if
    // the base is absent (never derived, or removed by deny_capabilities),
    // drop the hires variant too. Without this, deny_capabilities=zimage left
    // zimage_hires advertised (zimage:0 / zimage_hires:N), and the same latent
    // inconsistency existed for sdxl/flux2.
    for (const ModelFamily family : kImageFamilies) {
        if (!family_has_hires(family)) continue;
        if (!g.capabilities_derived.count(Capability::of(family)))
            g.capabilities_derived.erase(Capability::hires_of(family));
    }
    // (and no masked training without a family to train: a training capability
    // the deny pass has just taken away leaves none behind)
    if (!trains_any(g.capabilities_derived)) g.capabilities_derived.erase(kCapTrainMask);
}

bool gpu_has_capability(const GpuConfig& g, Capability cap) {
    return g.capabilities_derived.count(cap) > 0;
}

const CapabilitySet& known_capabilities() {
    // Every capability a card can have: THE table's (wire_words.hpp), less the
    // words that are only lanes.
    static const CapabilitySet caps = [] {
        CapabilitySet all;
        for (const auto& row : kCapabilityWords)
            if (row.of_card) all.insert(row.capability);
        return all;
    }();
    return caps;
}

// Capabilities that are published ONLY when a card actually has them, rather
// than always appearing with a zero lane.
//
// The established convention is to publish every family unconditionally: an LTX
// burrow still emits `sdxl: total=0`, and the bot reads total=0 as "cannot".
// That is fine for the families every burrow could in principle run, and
// changing it now would alter what four live families advertise.
//
// H3 is different and is deliberately handled differently: it is the ONE engine
// whose weights are on a single box, so a zero-lane h3 entry on every other
// burrow is not a harmless "not right now" — it is a standing claim about an
// engine that box has no files for, published to a bot that is choosing between
// two engines.
const CapabilitySet& conditional_capabilities() {
    // Training is opt-in per card, so a burrow with no training card must not
    // advertise a zero-lane training entry either.
    // EMBED likewise: only a burrow holding a vision tower file encodes.
    static const CapabilitySet caps = [] {
        CapabilitySet all = training_capabilities();
        all.insert(Capability::of(ModelFamily::MinimaxH3));
        all.insert(kCapEmbed);
        return all;
    }();
    return caps;
}

const CapabilitySet& slot_capabilities() {
    static const CapabilitySet caps = [] {
        CapabilitySet lanes;
        for (const ModelFamily family : main_lane_generate_families()) {
            lanes.insert(Capability::of(family));
            if (family_has_hires(family))
                lanes.insert(Capability::hires_of(family));
        }
        for (const Capability& capability : main_lane_other_capabilities()) lanes.insert(capability);
        return lanes;
    }();
    return caps;
}

const std::vector<ModelFamily>& main_lane_generate_families() {
    // Every family this daemon runs: the image families, then the video ones
    // (kImageFamilies, kVideoFamilies: THE two lists; none is written out here).
    static const std::vector<ModelFamily> fams = [] {
        std::vector<ModelFamily> all(kImageFamilies.begin(), kImageFamilies.end());
        all.insert(all.end(), kVideoFamilies.begin(), kVideoFamilies.end());
        return all;
    }();
    return fams;
}

const CapabilitySet& main_lane_other_capabilities() {
    static const CapabilitySet caps = { kCapUpscale, kCapBgRemove, kCapEmbed };
    return caps;
}

bool has_main_lane_generate_family(const CapabilitySet& caps) {
    for (const ModelFamily family : main_lane_generate_families())
        if (caps.count(Capability::of(family)) || caps.count(Capability::hires_of(family))) return true;
    return false;
}

bool has_main_lane_capability(const CapabilitySet& caps) {
    if (has_main_lane_generate_family(caps)) return true;
    for (const auto& c : main_lane_other_capabilities())
        if (caps.count(c)) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Tiny line-based INI parser. Section headers `[name]`, then `key = value`
// lines. Comments start with `#` or `;`. Whitespace around keys and values
// is trimmed. Values containing `,` are split on demand by caller helpers.
// ---------------------------------------------------------------------------

namespace {

std::string trim(std::string s) {
    auto not_ws = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_ws));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_ws).base(), s.end());
    return s;
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == ',') {
            auto t = trim(cur);
            if (!t.empty()) out.push_back(std::move(t));
            cur.clear();
        } else {
            cur += c;
        }
    }
    auto t = trim(cur);
    if (!t.empty()) out.push_back(std::move(t));
    return out;
}

[[noreturn]] void invalid_scalar(const std::string& key, const std::string& value,
                                  const std::string& expected) {
    throw std::runtime_error("config: " + key + " expects " + expected + ", got '" + value + "'");
}

// text_embed_batch_tokens below one longest text would leave such a text no
// forward to run in (its default is that minimum).
void check_text_embed_batch_tokens(const std::string& section, int tokens) {
    if (tokens < DefaultsConfig::kTextEmbedBatchTokensMin)
        throw std::runtime_error("config: [" + section + "] text_embed_batch_tokens must be at least " +
                                 std::to_string(DefaultsConfig::kTextEmbedBatchTokensMin) +
                                 " (one longest text), got " + std::to_string(tokens));
}

bool parse_bool(const std::string& key, const std::string& value) {
    const auto text = ascii_lower(trim(value));
    if (text == "true" || text == "yes" || text == "1" || text == "on") return true;
    if (text == "false" || text == "no" || text == "0" || text == "off") return false;
    invalid_scalar(key, value, "true/false, yes/no, 1/0, or on/off");
}

int parse_int(const std::string& key, const std::string& value) {
    const auto text = trim(value);
    std::size_t pos = 0;
    int number = 0;
    try {
        number = std::stoi(text, &pos);
    } catch (const std::exception&) {
        invalid_scalar(key, value, "an integer");
    }
    if (pos != text.size()) invalid_scalar(key, value, "an integer");
    return number;
}

double parse_double(const std::string& key, const std::string& value) {
    const auto text = trim(value);
    std::size_t pos = 0;
    double number = 0.0;
    try {
        number = std::stod(text, &pos);
    } catch (const std::exception&) {
        invalid_scalar(key, value, "a finite number");
    }
    if (pos != text.size() || !std::isfinite(number))
        invalid_scalar(key, value, "a finite number");
    return number;
}

// A section's keys, recording each one the loader looks up (find, count, or iterating the section), so a key
// nothing reads (misspelt, removed, put in the wrong section or before the first one) is said, not dropped.
class Values {
public:
    using Map = std::unordered_map<std::string, std::string>;
    Map::const_iterator find(const std::string& key) const { read_.insert(key); return map_.find(key); }
    std::size_t count(const std::string& key) const { read_.insert(key); return map_.count(key); }
    Map::const_iterator begin() const {
        named_whole();
        return map_.begin();
    }
    Map::const_iterator end() const { return map_.end(); }
    // Every key counted read: a section the loader already named as a whole (retired) is not said again key by key.
    void named_whole() const { for (const auto& entry : map_) read_.insert(entry.first); }
    bool empty() const { return map_.empty(); }
    void set(const std::string& key, std::string value, int line) {
        map_[key] = std::move(value);
        lines_[key] = line;
    }
    void clear() { map_.clear(); lines_.clear(); read_.clear(); }
    // The keys never looked up, each with the line it was set on (the last, when set twice), in line order.
    std::vector<std::pair<int, std::string>> unread() const {
        std::vector<std::pair<int, std::string>> out;
        for (const auto& [key, line] : lines_)
            if (!read_.contains(key)) out.emplace_back(line, key);
        std::sort(out.begin(), out.end());
        return out;
    }

private:
    Map map_;
    std::unordered_map<std::string, int> lines_;
    mutable std::set<std::string> read_;
};

struct Section {
    std::string name;
    Values values;

    std::string qualified_key(const std::string& key) const {
        return "[" + name + "] " + key;
    }
};
using Ini = std::vector<std::pair<std::string, Section>>;  // ordered

Ini parse_ini(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("config: cannot open " + path.string());
    }
    Ini ini;
    std::string current_section;
    Section current;
    std::string line;
    int lineno = 0;
    auto flush_section = [&]() {
        if (!current_section.empty() || !current.values.empty()) {
            current.name = current_section;
            ini.emplace_back(current_section, std::move(current));
            current.values.clear();
        }
    };
    while (std::getline(f, line)) {
        ++lineno;
        auto s = trim(line);
        if (s.empty() || s[0] == '#' || s[0] == ';') continue;
        if (s.front() == '[' && s.back() == ']') {
            flush_section();
            current_section = s.substr(1, s.size() - 2);
            continue;
        }
        const auto eq = s.find('=');
        if (eq == std::string::npos) {
            throw std::runtime_error("config: " + path.string() + ":" +
                std::to_string(lineno) + ": expected `key = value`");
        }
        auto k = trim(s.substr(0, eq));
        auto v = trim(s.substr(eq + 1));
        // Inline `#`/`;` comments: only when the marker is preceded by whitespace (audit: never at
        // index 0 — a value may legitimately START with one, e.g. a token; the old `i==0` branch
        // blanked it). A double-quoted value is passed VERBATIM (quotes stripped) so opaque secrets
        // like api_token survive embedded `#`/`;`/spaces.
        if (v.size() >= 2 && v.front() == '"' && v.back() == '"') {
            v = v.substr(1, v.size() - 2);
        } else {
            for (size_t i = 1; i < v.size(); ++i) {
                if ((v[i] == '#' || v[i] == ';') &&
                    std::isspace(static_cast<unsigned char>(v[i - 1])))
                {
                    v = trim(v.substr(0, i));
                    break;
                }
            }
        }
        current.values.set(k, v, lineno);
    }
    flush_section();
    return ini;
}

// Find a section by exact name; returns nullptr if missing.
const Section* find_section(const Ini& ini, const std::string& name) {
    for (const auto& [n, s] : ini) {
        if (n == name) return &s;
    }
    return nullptr;
}

// Find all sections whose name starts with `prefix` (case-sensitive).
std::vector<std::pair<std::string, const Section*>>
find_sections_with_prefix(const Ini& ini, const std::string& prefix) {
    std::vector<std::pair<std::string, const Section*>> out;
    for (const auto& [n, s] : ini) {
        if (n.rfind(prefix, 0) == 0) out.emplace_back(n, &s);
    }
    return out;
}

template <typename T>
T get_or(const Section& s, const std::string& key, T fallback);

template <>
std::string get_or<std::string>(const Section& s, const std::string& key, std::string fallback) {
    auto it = s.values.find(key);
    return (it == s.values.end()) ? std::move(fallback) : it->second;
}
template <>
int get_or<int>(const Section& s, const std::string& key, int fallback) {
    auto it = s.values.find(key);
    return (it == s.values.end()) ? fallback : parse_int(s.qualified_key(key), it->second);
}
template <>
bool get_or<bool>(const Section& s, const std::string& key, bool fallback) {
    auto it = s.values.find(key);
    return (it == s.values.end()) ? fallback : parse_bool(s.qualified_key(key), it->second);
}
template <>
double get_or<double>(const Section& s, const std::string& key, double fallback) {
    auto it = s.values.find(key);
    if (it == s.values.end()) return fallback;
    return parse_double(s.qualified_key(key), it->second);
}

std::optional<int> get_opt_int(const Section& s, const std::string& key) {
    auto it = s.values.find(key);
    if (it == s.values.end()) return std::nullopt;
    return parse_int(s.qualified_key(key), it->second);
}

// `max_parallel = ltx:1, anima:2` -> {{LTX,1},{Anima,2}}: each word read once into its ParallelKey (plan DESIGN
// 9.2 §3). A word that names no key is refused: it would cap nothing, and a key that silently does nothing reads
// as one that took effect.
//
// An absent key yields an EMPTY map, which means "no type is capped" — every
// type then inherits parallel_stages. That is deliberately different from a
// cap of 1: absence is "no opinion", not "one at a time".
ParallelLimits parse_max_parallel(const Section& s, const std::string& where) {
    ParallelLimits out;
    auto it = s.values.find("max_parallel");
    if (it == s.values.end()) return out;
    for (const auto& tok : split_csv(it->second)) {
        const auto colon = tok.find(':');
        if (colon == std::string::npos) {
            throw std::runtime_error(
                "config: [" + where + "] max_parallel entry '" + tok +
                "' is not <type>:<n> — e.g. max_parallel = ltx:1, anima:2");
        }
        std::string key = tok.substr(0, colon);
        const std::string val = tok.substr(colon + 1);
        // Trim; split_csv already strips the outer whitespace of each token.
        while (!key.empty() && std::isspace(static_cast<unsigned char>(key.back()))) key.pop_back();
        const auto parsed = parallel_key_from_wire(key);
        if (!parsed) {
            throw std::runtime_error(
                "config: [" + where + "] max_parallel '" + key + "' names no family and no group (a family's word, "
                "or video, image_families, upscale, bgremove, tag, embed, train)");
        }
        const int n = parse_int(s.qualified_key("max_parallel " + key), val);
        if (n < 0) {
            throw std::runtime_error(
                "config: [" + where + "] max_parallel " + key +
                " must be >= 0 (0 disables the type on this card)");
        }
        if (parsed->group == ParallelGroup::Video && n != 1) {
            throw std::runtime_error(
                "config: [" + where + "] max_parallel video must be 1; "
                "video jobs are exclusive for the lifetime of the job");
        }
        // A tag job takes none of a card's scheduler slots: it runs on the
        // card's tagger, one at a time, and the rest queue there. A cap on
        // it would cap nothing, and a key that silently does nothing reads as
        // one that took effect.
        // 0 keeps its meaning, "this card runs none": such a card is not a
        // tagging card even where its section pins a tagger
        // (Dispatcher::pinned_taggers), and it stays in the map as tag:0.
        if (parsed->group == ParallelGroup::Tag && n > 0) {
            spdlog::warn("config: [{}] max_parallel {}:{} has no effect and is ignored: a card runs one "
                         "tagger (the one its section pins), and tag jobs queue on it", where, key, n);
            continue;
        }
        out[*parsed] = n;
    }
    return out;
}

void validate_numeric_ranges(const Config& c) {
    for (const auto& [key, value] : std::initializer_list<std::pair<const char*, int>>{
            {"gpu_recovery_shutdown_seconds", c.defaults.gpu_recovery_shutdown_seconds},
            {"gpu_recovery_probe_attempts", c.defaults.gpu_recovery_probe_attempts},
            {"gpu_recovery_execution_failures", c.defaults.gpu_recovery_execution_failures}})
        if (value < 1 || value > 3600)
            invalid_scalar(std::string("[defaults] ") + key, std::to_string(value), "1..3600");
    // (below 10 s a card busy with one long call would read as dead)
    if (c.defaults.gpu_hang_seconds != 0 && (c.defaults.gpu_hang_seconds < 10 || c.defaults.gpu_hang_seconds > 3600))
        invalid_scalar("[defaults] gpu_hang_seconds", std::to_string(c.defaults.gpu_hang_seconds),
                       "0 (cards are not watched for hangs) or 10..3600");
    auto nonnegative = [](const std::string& key, double value) {
        if (value < 0.0) invalid_scalar(key, std::to_string(value), "a value >= 0");
    };
    auto float_range = [](const std::string& key, double value, bool positive) {
        if (value < 0.0 || value > std::numeric_limits<float>::max() ||
            (positive && static_cast<float>(value) <= 0.0f))
            invalid_scalar(key, std::to_string(value), positive ? "a positive finite float" : "a nonnegative finite float");
    };
    nonnegative("[caches] sdxl_baked_evict_priority", c.caches.sdxl_baked_evict_priority);
    for (const auto& [type, policy] : c.caches.type_policy)
        if (policy.evict_priority) nonnegative("[type-" + type + "] evict_priority", *policy.evict_priority);
    float_range("[sdxl] fp8_act_headroom", c.sdxl.fp8_act_headroom, true);
    float_range("[anima] fp8_act_headroom", c.anima.fp8_act_headroom, true);
    auto cache_ranges = [&](const std::string& section, const auto& config) {
        float_range(section + " fbcache_threshold", config.fbcache_threshold, false);
        nonnegative(section + " fbcache_warmup", config.fbcache_warmup);
        nonnegative(section + " fbcache_max_consec_skips", config.fbcache_max_consec_skips);
        if (config.fbcache_taylor_order < 0 || config.fbcache_taylor_order > 2)
            invalid_scalar(section + " fbcache_taylor_order", std::to_string(config.fbcache_taylor_order), "0, 1, or 2");
    };
    cache_ranges("[anima]", c.anima);
    cache_ranges("[minimax_h3]", c.minimax_h3);
    cache_ranges("[ltx]", c.ltx);
    cache_ranges("[moss]", c.moss);
    nonnegative("[ltx] eta", c.ltx.eta);
    if (c.ltx.sched_max_shift < c.ltx.sched_base_shift)
        invalid_scalar("[ltx] sched_max_shift", std::to_string(c.ltx.sched_max_shift), "a value >= sched_base_shift");
    if (c.ltx.sched_terminal < 0.0 || c.ltx.sched_terminal >= 1.0)
        invalid_scalar("[ltx] sched_terminal", std::to_string(c.ltx.sched_terminal), "a fraction in [0,1)");
    nonnegative("[scheduler] urgency_premium_budget_ms", c.scheduler.urgency_premium_budget_ms);
    nonnegative("[scheduler] urgency_free_budget_ms", c.scheduler.urgency_free_budget_ms);
}

}  // namespace

namespace {
// The [server] log keys: THE one parse, for load_config_from_ini and load_log_config alike.
void parse_log_keys(const Section& s, ServerConfig& server) {
    server.log_level = get_or<std::string>(s, "log_level", server.log_level);
    const std::set<std::string> levels{
        "trace", "debug", "info", "warning", "error", "critical", "off"};
    if (!levels.contains(server.log_level))
        throw std::runtime_error("config: [server] log_level must be trace, debug, "
                                 "info, warning, error, critical, or off");
    server.log_dir = get_or<std::string>(s, "log_dir", server.log_dir);
    if (server.log_dir.empty())
        throw std::runtime_error("config: [server] log_dir must not be empty");
    server.log_keep_gib = get_or<int>(s, "log_keep_gib", server.log_keep_gib);
    if (server.log_keep_gib < 0)
        throw std::runtime_error("config: [server] log_keep_gib must be 0 (keep everything) or more");
}
}  // namespace

ServerConfig load_log_config(const std::filesystem::path& path) {
    const auto ini = parse_ini(path);
    ServerConfig server;
    if (const auto* s = find_section(ini, "server")) parse_log_keys(*s, server);
    return server;
}

// Every key the load never looked up, said by file and line: a setting that does nothing must not pass for one
// that does. Said, not refused: a burrow whose INI still carries a removed key keeps starting.
void say_unread_keys(const Ini& ini, const std::filesystem::path& path) {
    for (const auto& [name, section] : ini)
        for (const auto& [line, key] : section.values.unread())
            spdlog::warn("[config] {}:{}: {}{} is never read: no setting of that name is used here (misspelt, "
                         "removed, in the wrong section, or one its section does not use as configured); ignored",
                         path.string(), line, name.empty() ? std::string("(before any [section]) ") : "[" + name + "] ",
                         key);
}

Config load_config_from_ini(const std::filesystem::path& path) {
    auto ini = parse_ini(path);
    Config c;
    // (on the way out, however the load returns; a load that throws has said why already)
    struct SayUnread {
        const Ini& ini;
        const std::filesystem::path& path;
        ~SayUnread() {
            if (std::uncaught_exceptions() != 0) return;
            try {
                say_unread_keys(ini, path);
            } catch (const std::exception& e) {   // (a destructor must not throw; this is said, never lost)
                std::fprintf(stderr, "[config] cannot report the INI's unread keys: %s\n", e.what());
            }
        }
    } say_unread{ini, path};

    if (auto* s = find_section(ini, "server")) {
        c.server.address        = get_or<std::string>(*s, "address",        c.server.address);
        parse_log_keys(*s, c.server);
        c.server.stage_output_fingerprints = get_or<bool>(*s, "stage_output_fingerprints", c.server.stage_output_fingerprints);
        c.server.kernel_profile_path = get_or<std::string>(*s, "kernel_profile_path", c.server.kernel_profile_path);
        c.server.port           = get_or<int>(*s, "port",                   c.server.port);
        c.server.io_threads     = get_or<int>(*s, "io_threads",             c.server.io_threads);
        c.server.hasher_threads = get_or<int>(*s, "hasher_threads",         c.server.hasher_threads);
        c.server.enabled        = get_or<bool>(*s, "enabled",               c.server.enabled);
        c.server.api_token      = get_or<std::string>(*s, "api_token",      c.server.api_token);
        // io_threads is the io_context thread COUNT, looped over verbatim when
        // the server starts. At 0 the loop body never runs: no thread ever polls
        // the acceptor, so the daemon binds the port, logs "listening on ...",
        // advertises itself to the fleet and answers NOTHING. A burrow that is
        // silently off the fleet while looking healthy is the worst failure this
        // config can produce, and 0 is never a meaningful request of a daemon
        // whose only job is to serve. Reject by name rather than clamp — a
        // clamp would run fine and leave the operator believing the key did
        // something.
        if (c.server.io_threads < 1) {
            throw std::runtime_error(
                "config: [server] io_threads = " + std::to_string(c.server.io_threads) +
                " — must be >= 1. At 0 the daemon binds its port and serves no "
                "request at all, while still logging that it is listening.");
        }
        if (c.server.port < 1 || c.server.port > 65535) {
            throw std::runtime_error(
                "config: [server] port = " + std::to_string(c.server.port) +
                " — must be 1..65535");
        }
    }

    if (auto* s = find_section(ini, "dirs")) {
        if (auto it = s->values.find("cache"); it != s->values.end()) c.dirs.cache = it->second;
        if (auto it = s->values.find("checkpoints"); it != s->values.end()) c.dirs.checkpoints = it->second;
        if (auto it = s->values.find("loras");       it != s->values.end()) c.dirs.loras       = it->second;
        if (auto it = s->values.find("embeddings");  it != s->values.end()) c.dirs.embeddings  = it->second;
        if (auto it = s->values.find("zimage");      it != s->values.end()) c.dirs.zimage      = it->second;
        if (auto it = s->values.find("flux2");       it != s->values.end()) c.dirs.flux2       = it->second;
        if (auto it = s->values.find("anima");       it != s->values.end()) c.dirs.anima       = it->second;
        if (auto it = s->values.find("ltx");         it != s->values.end()) c.dirs.ltx         = it->second;
        if (auto it = s->values.find("h3");          it != s->values.end()) c.dirs.h3          = it->second;
        if (auto it = s->values.find("moss");        it != s->values.end()) c.dirs.moss        = it->second;
        if (auto it = s->values.find("upscalers");   it != s->values.end()) c.dirs.upscalers   = it->second;
        if (auto it = s->values.find("taggers");     it != s->values.end()) c.dirs.taggers     = it->second;
        if (auto it = s->values.find("bgremovers");  it != s->values.end()) c.dirs.bgremovers  = it->second;
        if (auto it = s->values.find("embedders");   it != s->values.end()) c.dirs.embedders   = it->second;
        if (s->values.count("vlm")) retired_config_name("vlm", "[dirs]");
        if (auto it = s->values.find("vaes");        it != s->values.end()) c.dirs.vaes        = it->second;
        c.dirs.reconcile_minutes = get_or<int>(*s, "reconcile_minutes", c.dirs.reconcile_minutes);
    }

    if (auto* s = find_section(ini, "llm")) {
        c.llm.name        = get_or<std::string>(*s, "name", "");
        c.llm.dir         = get_or<std::string>(*s, "dir", "");
        c.llm.api_key     = get_or<std::string>(*s, "api_key", "");
        c.llm.step_tokens = get_or<int>(*s, "step_tokens", static_cast<int>(c.llm.step_tokens));
        c.llm.kv_dtype    = ascii_lower(get_or<std::string>(*s, "kv_dtype", c.llm.kv_dtype));
        c.llm.speculate   = get_or<bool>(*s, "speculate", c.llm.speculate);
        if (c.llm.name.empty() || c.llm.dir.empty())
            throw std::runtime_error("[llm]: name and dir are required");
        if (c.llm.step_tokens < 256)
            throw std::runtime_error("[llm]: step_tokens must be at least 256");
        if (c.llm.kv_dtype != "bf16" && c.llm.kv_dtype != "fp8_e4m3" && c.llm.kv_dtype != "fp8_e5m2")
            throw std::runtime_error("[llm]: kv_dtype must be bf16, fp8_e4m3 or fp8_e5m2");
    }

    if (auto* s = find_section(ini, "vae")) {
        c.vae.sdxl   = get_or<std::string>(*s, "sdxl",   "");
        c.vae.sd15   = get_or<std::string>(*s, "sd15",   "");
        c.vae.zimage = get_or<std::string>(*s, "zimage", "");
        // audit: to_lower so case variants (BF16/Fp16) normalize instead of hard-erroring at startup;
        // the stored value is the canonical lowercase form.
        c.vae.standalone_dtype = ascii_lower(
            get_or<std::string>(*s, "standalone_dtype", c.vae.standalone_dtype));
        c.vae.embedded_dtype = ascii_lower(
            get_or<std::string>(*s, "embedded_dtype",   c.vae.embedded_dtype));
        for (const auto* v : {&c.vae.standalone_dtype, &c.vae.embedded_dtype}) {
            if (*v != "fp32" && *v != "fp16" && *v != "bf16") {
                throw std::runtime_error(
                    "[vae] standalone_dtype/embedded_dtype must be one of "
                    "fp32|fp16|bf16, got '" + *v + "'");
            }
        }
    }

    if (auto* s = find_section(ini, "tokenizers")) {
        if (auto it = s->values.find("clip");  it != s->values.end()) c.tokenizers.clip  = it->second;
        if (auto it = s->values.find("qwen3"); it != s->values.end()) c.tokenizers.qwen3 = it->second;
        if (auto it = s->values.find("t5");    it != s->values.end()) c.tokenizers.t5    = it->second;
    }

    // ---- [cache-N] pools + [type-<name>] policy --------------------------
    // Discovered with the same prefix mechanism [GPU-<uuid>] uses. Validation
    // here is FATAL and names the offending section: a pool that silently maps
    // nowhere is the class of bug that left a card unconfigured and idle for
    // hours, and a model in no pool at all would have no budget and no LRU.
    for (auto [name, sptr] : find_sections_with_prefix(ini, "cache-")) {
        const Section& sec = *sptr;
        PoolConfig p;
        p.id      = name.substr(std::string("cache-").size());
        p.forever = get_or<bool>(sec, "forever", false);
        const int gib = std::max(0, get_or<int>(sec, "size_gib", 0));
        p.size_bytes = static_cast<std::size_t>(gib) * 1024ULL * 1024ULL * 1024ULL;
        if (p.size_bytes == 0) {
            throw std::runtime_error("config: [" + name + "] has no size_gib");
        }
        p.is_default = get_or<bool>(sec, "default", false);
        const std::string types = get_or<std::string>(sec, "types", "");
        // A catch-all with no `types` is legitimate — "everything else lives
        // here" is a complete description of a pool. Any other empty pool is
        // dead budget.
        if (types.empty() && !p.is_default) {
            throw std::runtime_error("config: [" + name + "] declares no types and is not "
                                     "`default = true` — a pool nothing masters in is dead "
                                     "budget");
        }
        for (const auto& t : split_csv(types)) {
            if (retired_config_name(t, "[" + name + "] types")) continue;
            auto mt = ModelType::parse(t);
            if (!mt) {
                throw std::runtime_error("config: [" + name + "] types: unknown type '" +
                                         t + "'");
            }
            p.types.push_back(*mt);
        }
        c.caches.pools.push_back(std::move(p));
    }
    for (auto [name, sptr] : find_sections_with_prefix(ini, "type-")) {
        const std::string tname = name.substr(std::string("type-").size());
        if (retired_config_name(tname, "[" + name + "]")) {
            sptr->values.named_whole();
            continue;
        }
        if (!ModelType::parse(tname)) {
            throw std::runtime_error("config: [" + name + "] names an unknown type '" +
                                     tname + "'");
        }
        TypePolicy tp;
        if (sptr->values.count("evict_priority")) tp.evict_priority = get_or<double>(*sptr, "evict_priority", 1.0);
        c.caches.type_policy[tname] = tp;
    }
    // NO POOLS IS FATAL, HERE, AT PARSE.
    //
    // Every validation below sits behind `!pools.empty()`, so an INI with no
    // [cache-N] section skipped all of it and booted perfectly clean: ModelCache
    // initialised, the daemon advertised its capabilities, the bot handed it
    // work, and then EVERY load threw out of pool_for() ("no pool claims type
    // ...") because no pool claims anything. A burrow that reports healthy and
    // fails 100% of pulled jobs is the worst possible failure shape, and it is
    // exactly the deferred-failure class plan §6 requires to be rejected at
    // parse.
    //
    // This was survivable only while the legacy Cache<T> stores still carried
    // the load; they are deleted (cache.hpp, -428 lines), so there is no longer
    // any fallback for the empty case to fall back TO.
    if (c.caches.pools.empty()) {
        throw std::runtime_error(
            "config: no [cache-N] sections — the daemon would start, advertise, "
            "and then fail every single load with 'no pool claims type ...'. "
            "Define at least one host cache pool, e.g.:\n"
            "  [cache-1]\n"
            "  size_gib = 32\n"
            "  types    = sdxl\n"
            "  default  = true");
    }
    {
        // A type in two pools has two budgets and two LRUs, so which one owns a
        // model would depend on load order. Reject rather than pick.
        std::map<std::string, std::string> owner;
        for (const auto& p : c.caches.pools) {
            for (const auto& t : p.types) {
                const std::string tn = t.name();
                auto [it, fresh] = owner.emplace(tn, p.id);
                if (!fresh) {
                    throw std::runtime_error("config: type '" + tn + "' is claimed by both [cache-" +
                                             it->second + "] and [cache-" + p.id + "]");
                }
            }
        }
        // Naming a family alone claims its sub-roles too, UNLESS another pool
        // named one explicitly. That keeps `types = sdxl` meaning the obvious
        // thing while still letting an operator move just the LoRAs elsewhere.
        for (auto& p : c.caches.pools) {
            std::vector<ModelType> implied;
            for (const auto& t : p.types) {
                // Checkpoint role only. The `|| role_is_standalone(t.role)` that
                // used to be here was tautologically false: short-circuit means
                // it is evaluated only when the role IS Checkpoint, and
                // role_is_standalone is true only for Upscaler/BgRemover/Vlm/
                // Tagger. It read as a second, independent condition and was not
                // one.
                if (t.role != ModelRole::Checkpoint) continue;
                for (ModelRole r : {ModelRole::Lora, ModelRole::Bake, ModelRole::Vae}) {
                    const ModelType sub{t.family, r};
                    if (!owner.count(sub.name())) {
                        implied.push_back(sub);
                        owner[sub.name()] = p.id;
                    }
                }
            }
            for (auto& t : implied) p.types.push_back(t);
        }
        // Every type the build can produce must land somewhere. A missing one
        // means a model with no budget and no eviction policy at runtime —
        // ModelCache::pool_for THROWS on an unclaimed type, and a denied family
        // is not proof of unreachability (deny_capabilities gates on the
        // canonicalised op tag, so it is not a residency fence).
        //
        // But that invariant does NOT require the operator to spell out all of
        // ModelType::all(). Requiring it made a single-purpose burrow declare
        // budgets for every family in the build — a dedicated LTX box had to
        // name sd15/zimage/flux2/wan/vlm/tag/upscale/bgremove to boot — and made
        // adding a family to ModelType::all() break every existing config at
        // once. The catch-all absorbs the remainder instead.
        PoolConfig* fallback = nullptr;
        for (auto& p : c.caches.pools) {
            if (!p.is_default) continue;
            if (fallback) {
                throw std::runtime_error("config: [cache-" + fallback->id + "] and [cache-" +
                                         p.id + "] both declare `default = true` — only one "
                                         "pool can be the catch-all");
            }
            fallback = &p;
        }
        // One pool and no explicit default: it is the ONLY place a master could
        // go, so there is nothing to choose between. That is not a silent guess,
        // and it is what makes a single-purpose burrow a two-line config.
        if (!fallback && c.caches.pools.size() == 1) fallback = &c.caches.pools.front();

        std::vector<std::string> absorbed;
        std::string missing;
        for (const auto& t : ModelType::all()) {
            const std::string tn = t.name();
            if (owner.count(tn)) continue;
            if (!fallback) {
                if (!missing.empty()) missing += ", ";
                missing += tn;
                continue;
            }
            fallback->types.push_back(t);
            owner[tn] = fallback->id;
            absorbed.push_back(tn);
        }
        if (!missing.empty()) {
            throw std::runtime_error(
                "config: no [cache-N] pool claims these types: " + missing +
                " — either list them in a pool's `types`, or mark one pool "
                "`default = true` to absorb everything not named explicitly");
        }
        if (!absorbed.empty()) {
            // Logged, never silent: which families landed in the catch-all must
            // be visible without reading this parser.
            std::string list;
            for (const auto& n : absorbed) {
                if (!list.empty()) list += ", ";
                list += n;
            }
            spdlog::info("config: [cache-{}] is the catch-all — it also claims {} type(s) "
                         "no pool named: {}", fallback->id, absorbed.size(), list);
        }
    }

    if (auto* s = find_section(ini, "caches")) {
        // RETIRED KNOBS. checkpoint_gib / lora_gib / vae_gib / ltx_gib bounded
        // the Cache<CachedSafetensors> file stores, which are deleted. Ignoring
        // a knob that is still in an operator's file would be the silent-default
        // failure this config parser exists to prevent -- on the box where
        // checkpoint_gib = 350, silently dropping it looks identical to it
        // working. Fail loudly and name the replacement instead.
        for (const char* dead : {"checkpoint_gib", "lora_gib", "vae_gib", "ltx_gib"}) {
            if (s->values.find(dead) != s->values.end()) {
                throw std::runtime_error(
                    std::string("config: [caches] ") + dead + " is RETIRED — the file "
                    "caches it bounded are gone. Host budgets are now [cache-N] "
                    "size_gib. Remove this key.");
            }
        }
        // The disk caches' budgets, one rule (the field comments say what each default is and why): -1 off,
        // 0 on with no limit, N on and capped at N GiB; an absent key leaves the struct's value.
        const auto disk_cache_gib = [&](const char* key, int& value) {
            value = get_or<int>(*s, key, value);
            if (value < -1)
                throw std::runtime_error(std::string("config: [caches] ") + key + " = " + std::to_string(value) +
                                         " is not a size. Use -1 to disable, 0 for no limit, or a positive number "
                                         "of GiB.");
        };
        disk_cache_gib("fp8_disk_cache_gib", c.caches.fp8_disk_cache_gib);
        disk_cache_gib("moss_bake_disk_cache_gib", c.caches.moss_bake_disk_cache_gib);
        disk_cache_gib("plan_disk_cache_gib", c.caches.plan_disk_cache_gib);
        c.caches.sdxl_baked_evict_priority =
            get_or<double>(*s, "sdxl_baked_evict_priority", c.caches.sdxl_baked_evict_priority);
        c.caches.staging_ring_count = get_or<int>(*s, "staging_ring_count", c.caches.staging_ring_count);
        c.caches.staging_buffer_mib = get_or<int>(*s, "staging_buffer_mib", c.caches.staging_buffer_mib);
        c.caches.staging_copy_threads = get_or<int>(
            *s, "staging_copy_threads", c.caches.staging_copy_threads);
        c.caches.staging_copy_chunk_mib = get_or<int>(
            *s, "staging_copy_chunk_mib", c.caches.staging_copy_chunk_mib);
        // Clamped HERE to the gate's own contract [1, 64] so Config is never in an invalid
        // state whichever consumer reads it, and so the reload handler's "changed?" test
        // compares like with like (an out-of-range INI value otherwise reported the key
        // as applied on every reload while the effective permit count never moved).
        c.caches.max_parallel_loads = std::clamp(
            get_or<int>(*s, "max_parallel_loads", c.caches.max_parallel_loads), 1, 64);
        c.caches.materialise_threads = get_or<int>(*s, "materialise_threads", c.caches.materialise_threads);
        // Finding E: every *_gib / *_mib here is later multiplied by 1024^n and
        // cast to size_t. A negative value would wrap to an enormous unsigned
        // size. Floor each to >= 0 at the parse boundary so no downstream cast
        // can underflow. Non-negative values are unchanged.
        c.caches.staging_buffer_mib = std::max(0, c.caches.staging_buffer_mib);
        c.caches.staging_copy_threads = std::clamp(c.caches.staging_copy_threads, 1, 64);
        c.caches.staging_copy_chunk_mib = std::max(1, c.caches.staging_copy_chunk_mib);
    }

    if (auto* s = find_section(ini, "defaults")) {
        c.defaults.batch_window_ms       = std::max(0, get_or<int>(*s, "batch_window_ms", c.defaults.batch_window_ms));
        c.defaults.batch_max             = std::clamp(get_or<int>(*s, "batch_max", c.defaults.batch_max), 1, 16);
        c.defaults.vae_tile_batch        = get_or<int>(*s, "vae_tile_batch",        c.defaults.vae_tile_batch);
        // RETIRED [defaults] VRAM knobs: parsed into fields nothing read, which
        // is the silent-default failure this parser exists to prevent (main.cpp
        // states the parser rejects them). Fail loudly and name the removal.
        for (const char* dead : {"vram_safety_margin_mib", "vram_fence_floor_mib",
                                 "vram_admission_mode", "vram_admission_defer", "vram_max_defers"}) {
            if (s->values.find(dead) != s->values.end())
                throw std::runtime_error(
                    std::string("config: [defaults] ") + dead + " is RETIRED — the arena "
                    "allocator replaced the ledger/admission machinery it tuned. Remove this key.");
        }
        c.defaults.max_parallel          = parse_max_parallel(*s, "defaults");
        c.defaults.upscale_tile_batch    = get_or<int>(*s, "upscale_tile_batch",    c.defaults.upscale_tile_batch);
        c.defaults.text_embed_batch_tokens = get_or<int>(*s, "text_embed_batch_tokens", c.defaults.text_embed_batch_tokens);
        check_text_embed_batch_tokens("defaults", c.defaults.text_embed_batch_tokens);
        c.defaults.cudnn_workspace_mib   = get_or<int>(*s, "cudnn_workspace_mib",   c.defaults.cudnn_workspace_mib);
        c.defaults.prefetch_depth        = get_or<int>(*s, "prefetch_depth",        c.defaults.prefetch_depth);
        c.defaults.max_input_edge        = get_or<int>(*s, "max_input_edge",        c.defaults.max_input_edge);
        c.defaults.max_output_edge       = get_or<int>(*s, "max_output_edge",       c.defaults.max_output_edge);
        c.defaults.cache_interval        = get_or<int>(*s, "cache_interval",        c.defaults.cache_interval);
        c.defaults.cache_branch_id       = get_or<int>(*s, "cache_branch_id",       c.defaults.cache_branch_id);
        c.defaults.hires_cache_interval  = get_or<int>(*s, "hires_cache_interval",  c.defaults.hires_cache_interval);
        c.defaults.overprovision_resident = get_or<int>(*s, "overprovision_resident", c.defaults.overprovision_resident);
        c.defaults.overprovision_cold    = get_or<int>(*s, "overprovision_cold",    c.defaults.overprovision_cold);
        c.defaults.prefetch_depth_override = get_or<int>(*s, "prefetch_depth_override", c.defaults.prefetch_depth_override);
        c.defaults.safetensors_read_threads   = get_or<int>(*s, "safetensors_read_threads",   c.defaults.safetensors_read_threads);
        c.defaults.safetensors_read_chunk_mib = get_or<int>(*s, "safetensors_read_chunk_mib", c.defaults.safetensors_read_chunk_mib);
        c.defaults.block_probe             = get_or<bool>(*s, "block_probe", c.defaults.block_probe);
        c.defaults.arena_verify            = get_or<bool>(*s, "arena_verify", c.defaults.arena_verify);
        c.defaults.fp8_nan_trace           = get_or<bool>(*s, "fp8_nan_trace", c.defaults.fp8_nan_trace);
        c.defaults.fp8_nan_trace_amax      = get_or<bool>(*s, "fp8_nan_trace_amax", c.defaults.fp8_nan_trace_amax);
        // RETIRED [defaults] knobs that never changed sizing: a deployed INI that still sets one keeps
        // starting, and the operator is told by name that it has no effect (never accepted silently).
        static const std::pair<const char*, const char*> kNoEffect[] = {
            {"video_mode_dwell_ms", "staged video reservations/drain replace it"},
            {"video_oom_reclaim_ms", "exact stage admission/recovery replace it"},
            {"vram_emptycache_min_reclaim_mib", "the arena allocator has no pool reclaim to gate"},
            {"vram_admission_reject", "committed resource plans replaced the admission ladder"},
            {"vram_prefetch_reserve_mib", "the streaming rings are the committed plan's"},
            {"defrag_fragmentation_threshold", "the arena allocator replaced the defrag teardown"},
            {"frag_enabled", "the arena allocator replaced the defrag teardown"},
            {"frag_min_inactive_mib", "the arena allocator replaced the defrag teardown"},
            {"frag_min_teardown_interval_s", "the arena allocator replaced the defrag teardown"},
        };
        for (const auto& [dead, why] : kNoEffect)
            if (s->values.count(dead)) spdlog::warn("[config] [defaults] {} is retired ({}); ignored", dead, why);
        c.defaults.video_model_sticky_jobs = get_or<int>(*s, "video_model_sticky_jobs", c.defaults.video_model_sticky_jobs);
        c.defaults.video_model_sticky_ms   = get_or<int>(*s, "video_model_sticky_ms",   c.defaults.video_model_sticky_ms);
        c.defaults.gpu_recovery_shutdown_seconds = get_or<int>(*s, "gpu_recovery_shutdown_seconds", c.defaults.gpu_recovery_shutdown_seconds);
        c.defaults.gpu_recovery_probe_attempts = get_or<int>(*s, "gpu_recovery_probe_attempts", c.defaults.gpu_recovery_probe_attempts);
        c.defaults.gpu_recovery_execution_failures = get_or<int>(*s, "gpu_recovery_execution_failures", c.defaults.gpu_recovery_execution_failures);
        c.defaults.gpu_hang_seconds = get_or<int>(*s, "gpu_hang_seconds", c.defaults.gpu_hang_seconds);
        c.defaults.nvenc_max_sessions    = get_or<int>(*s, "nvenc_max_sessions",    c.defaults.nvenc_max_sessions);
        c.defaults.nvenc_max_width = get_or<int>(*s, "nvenc_max_width", c.defaults.nvenc_max_width);
        c.defaults.nvenc_max_height = get_or<int>(*s, "nvenc_max_height", c.defaults.nvenc_max_height);
        c.defaults.nvenc_min_width = get_or<int>(*s, "nvenc_min_width", c.defaults.nvenc_min_width);
        c.defaults.nvenc_min_height = get_or<int>(*s, "nvenc_min_height", c.defaults.nvenc_min_height);
        if (c.defaults.nvenc_max_sessions <= 0 || c.defaults.nvenc_max_width <= 0 ||
            c.defaults.nvenc_max_height <= 0 || c.defaults.nvenc_max_width % 2 || c.defaults.nvenc_max_height % 2)
            throw std::invalid_argument("[defaults] NVENC sessions must be positive and maximum dimensions positive and even");
        if (c.defaults.nvenc_min_width <= 0 || c.defaults.nvenc_min_height <= 0
            || c.defaults.nvenc_min_width > c.defaults.nvenc_max_width
            || c.defaults.nvenc_min_height > c.defaults.nvenc_max_height)
            throw std::invalid_argument("[defaults] NVENC minimum dimensions must be positive and no larger than the maximum");
        c.defaults.thermal_trace         = get_or<std::string>(*s, "thermal_trace", c.defaults.thermal_trace);
        c.defaults.cuda_alloc_conf       = get_or<std::string>(*s, "cuda_alloc_conf", c.defaults.cuda_alloc_conf);
        c.defaults.fb_allocator          = get_or<std::string>(*s, "fb_allocator", c.defaults.fb_allocator);
        c.defaults.fb_simulate_poison_device =
            get_or<int>(*s, "fb_simulate_poison_device", c.defaults.fb_simulate_poison_device);
        c.defaults.fb_arena_mib          = get_or<int>(*s, "fb_arena_mib", c.defaults.fb_arena_mib);
        c.defaults.fb_arena_pct          = get_or<int>(*s, "fb_arena_pct", c.defaults.fb_arena_pct);
        c.defaults.fb_arena_reserve_mib  = get_or<int>(*s, "fb_arena_reserve_mib",
                                                       c.defaults.fb_arena_reserve_mib);
        c.defaults.fb_arena_weights      = get_or<bool>(*s, "fb_arena_weights", c.defaults.fb_arena_weights);
        c.defaults.fb_arena_slots        = get_or<bool>(*s, "fb_arena_slots", c.defaults.fb_arena_slots);
        for (const auto& m : split_csv(get_or<std::string>(*s, "always_stream", "")))
            c.defaults.always_stream.insert(m);
    }

    // [sdxl] — SDXL family tunables. fp8 is EXPERIMENTAL and defaults off; see SdxlTuning.
    if (auto* s = find_section(ini, "sdxl")) {
        c.sdxl.fp8                    = get_or<bool>(*s, "fp8",                    c.sdxl.fp8);
        c.sdxl.fp8_per_channel        = get_or<bool>(*s, "fp8_per_channel",        c.sdxl.fp8_per_channel);
        c.sdxl.fp8_protect_ffn_down   = get_or<bool>(*s, "fp8_protect_ffn_down",   c.sdxl.fp8_protect_ffn_down);
        c.sdxl.fp8_act_headroom       = get_or<double>(*s, "fp8_act_headroom",     c.sdxl.fp8_act_headroom);
        c.sdxl.fp8_dynamic_act        = get_or<bool>(*s, "fp8_dynamic_act",        c.sdxl.fp8_dynamic_act);
        c.sdxl.fp8_calib_forwards     = get_or<int>(*s, "fp8_calib_forwards",      c.sdxl.fp8_calib_forwards);
        const auto kernels = get_or<std::string>(*s, "fp8_kernels", "cublas");
        if (kernels != "cublas" && kernels != "handwritten")
            throw std::runtime_error("[sdxl] fp8_kernels must be cublas or handwritten, not " + kernels);
        c.sdxl.fp8_handwritten = kernels == "handwritten";
        c.sdxl.sage = get_or<bool>(*s, "sage", c.sdxl.sage);
        c.sdxl.fp8_conv = get_or<bool>(*s, "fp8_conv", c.sdxl.fp8_conv);
        if (c.sdxl.fp8_conv && !(c.sdxl.fp8 && c.sdxl.fp8_handwritten))
            throw std::runtime_error("[sdxl] fp8_conv needs fp8 = true and fp8_kernels = handwritten");
        const auto conv_format = get_or<std::string>(*s, "fp8_conv_format", "e4m3");
        if (conv_format != "e4m3" && conv_format != "int8")
            throw std::runtime_error("[sdxl] fp8_conv_format must be e4m3 or int8, not " + conv_format);
        c.sdxl.fp8_conv_int8 = conv_format == "int8";
        if (c.sdxl.fp8_conv_int8 && !c.sdxl.fp8_conv)
            throw std::runtime_error("[sdxl] fp8_conv_format = int8 needs fp8_conv = true");
        c.sdxl.fp8_conv_probe = get_or<bool>(*s, "fp8_conv_probe", c.sdxl.fp8_conv_probe);
        if (c.sdxl.fp8_conv_probe && !c.sdxl.fp8_conv)
            throw std::runtime_error("[sdxl] fp8_conv_probe needs fp8_conv = true");
        c.sdxl.linear_int8 = get_or<bool>(*s, "linear_int8", c.sdxl.linear_int8);
        if (c.sdxl.linear_int8 && !(c.sdxl.fp8 && c.sdxl.fp8_handwritten))
            throw std::runtime_error("[sdxl] linear_int8 needs fp8 = true and fp8_kernels = handwritten");
        c.sdxl.fp8_kernel_table = get_or<std::string>(*s, "fp8_kernel_table", "");
        // (a relative table path is the INI's neighbour, not the daemon's working directory's)
        if (!c.sdxl.fp8_kernel_table.empty() && c.sdxl.fp8_kernel_table.is_relative())
            c.sdxl.fp8_kernel_table = path.parent_path() / c.sdxl.fp8_kernel_table;
    }

    if (auto* s = find_section(ini, "kernel_tuning")) {
        c.kernel_tuning.enabled = get_or<bool>(*s, "enabled", c.kernel_tuning.enabled);
        c.kernel_tuning.measure = get_or<bool>(*s, "measure", c.kernel_tuning.measure);
        c.kernel_tuning.table   = get_or<std::string>(*s, "table", "");
        // (a relative table path is the INI's neighbour, not the daemon's working directory's)
        if (!c.kernel_tuning.table.empty() && c.kernel_tuning.table.is_relative())
            c.kernel_tuning.table = path.parent_path() / c.kernel_tuning.table;
    }

    // [moss] — MOSS-Image files (inside [dirs] moss) and sampling.
    if (auto* s = find_section(ini, "moss")) {
        c.moss.text_encoder   = get_or<std::string>(*s, "text_encoder",   c.moss.text_encoder);
        c.moss.vae            = get_or<std::string>(*s, "vae",            c.moss.vae);
        c.moss.tokenizer      = get_or<std::string>(*s, "tokenizer",      c.moss.tokenizer);
        c.moss.distill_dir    = get_or<std::string>(*s, "distill_dir",    c.moss.distill_dir);
        c.moss.distill_suffix = get_or<std::string>(*s, "distill_suffix", c.moss.distill_suffix);
        c.moss.edit_adapter   = get_or<std::string>(*s, "edit_adapter",   c.moss.edit_adapter);
        c.moss.edit_layout    = get_or<std::string>(*s, "edit_layout",    c.moss.edit_layout);
        if (c.moss.edit_layout != "text_start" && c.moss.edit_layout != "image_frame")
            throw std::runtime_error("config: [moss] edit_layout must be text_start (Moss-Image-Edit) or image_frame "
                                     "(ai-toolkit's edit training), not '" + c.moss.edit_layout + "'");
        for (const char* removed : {"bake_dir", "bake_dir_gib"})
            if (s->values.count(removed))
                throw std::runtime_error(std::string("config: [moss] ") + removed + " is removed. The merged-LoRA "
                    "disk cache is [caches] moss_bake_disk_cache_gib (a size in GiB, in [dirs] cache). Remove this key.");
        const auto skip_layers = [&](const char* name, std::vector<int>& layers) {
            const auto it = s->values.find(name);
            if (it == s->values.end()) return;
            layers.clear();
            std::stringstream list(it->second);
            for (std::string item; std::getline(list, item, ',');) {
                item.erase(0, item.find_first_not_of(" \t"));
                item.erase(item.find_last_not_of(" \t") + 1);
                if (item.empty()) continue;
                std::size_t read = 0;
                int layer = -1;
                try { layer = std::stoi(item, &read); } catch (const std::exception&) { read = 0; }
                if (read != item.size() || layer < 0)
                    throw std::runtime_error(std::string("config: [moss] ") + name + " must be block indices >= 0, got '" +
                                             item + "'");
                layers.push_back(layer);
            }
        };
        skip_layers("uncond_skip_layers", c.moss.uncond_skip_layers);
        skip_layers("edit_uncond_skip_layers", c.moss.edit_uncond_skip_layers);
        // The disk store of LoRA-merged DiTs (a relative path is the INI's neighbour).
        c.moss.sage              = get_or<bool>(*s, "sage", c.moss.sage);
        c.moss.cfg_interval_low  = get_or<double>(*s, "cfg_interval_low",  c.moss.cfg_interval_low);
        c.moss.cfg_interval_high = get_or<double>(*s, "cfg_interval_high", c.moss.cfg_interval_high);
        c.moss.fbcache                  = get_or<bool>(*s, "fbcache", c.moss.fbcache);
        c.moss.fbcache_threshold        = get_or<double>(*s, "fbcache_threshold", c.moss.fbcache_threshold);
        c.moss.fbcache_warmup           = get_or<int>(*s, "fbcache_warmup", c.moss.fbcache_warmup);
        c.moss.fbcache_max_consec_skips = get_or<int>(*s, "fbcache_max_consec_skips", c.moss.fbcache_max_consec_skips);
        c.moss.fbcache_taylor_order     = get_or<int>(*s, "fbcache_taylor_order", c.moss.fbcache_taylor_order);
        if (!(c.moss.cfg_interval_low >= 0.0 && c.moss.cfg_interval_low <= c.moss.cfg_interval_high &&
              c.moss.cfg_interval_high <= 1.0))
            throw std::runtime_error("config: [moss] cfg_interval_low/high must satisfy 0 <= low <= high <= 1");
    }

    // [moss-full-precision] — <DiT file> = <bf16 file> [+ <LoRA file>[@<strength>]]...
    // The source each INT8 DiT was quantised from: a LoRA stack is merged into it
    // and the result quantised once (a merge into the INT8 weights themselves
    // rounds most of a LoRA away). Paths are inside [dirs] moss or absolute.
    if (auto* s = find_section(ini, "moss-full-precision")) {
        const auto trim = [](std::string text) {
            text.erase(0, text.find_first_not_of(" \t"));
            text.erase(text.find_last_not_of(" \t") + 1);
            return text;
        };
        for (const auto& [dit, value] : s->values) {
            const auto refuse = [&](const std::string& why) {
                return std::runtime_error("config: [moss-full-precision] " + dit + " = " + value + ": " + why);
            };
            // Parts are separated by " + " (a '+' with space on both sides, so a
            // file name may hold a '+'); a LoRA part may end in "@<strength>".
            std::vector<std::string> parts;
            std::size_t from = 0;
            for (;;) {
                std::size_t at = from;
                for (;;) {
                    at = value.find('+', at);
                    if (at == std::string::npos) break;
                    if (at > 0 && at + 1 < value.size() && std::isspace(static_cast<unsigned char>(value[at - 1])) &&
                        std::isspace(static_cast<unsigned char>(value[at + 1])))
                        break;
                    ++at;
                }
                parts.push_back(trim(value.substr(from, at == std::string::npos ? std::string::npos : at - from)));
                if (at == std::string::npos) break;
                from = at + 1;
            }
            MossConfig::FullPrecision entry;
            for (std::size_t i = 0; i < parts.size(); ++i) {
                auto part = parts[i];
                if (part.empty()) throw refuse("an empty part");
                if (i == 0) { entry.weights = part; continue; }
                float strength = 1.0f;
                if (const auto at = part.rfind('@'); at != std::string::npos) {
                    std::size_t read = 0;
                    const auto text = trim(part.substr(at + 1));
                    try { strength = std::stof(text, &read); } catch (const std::exception&) { read = 0; }
                    if (read == 0 || read != text.size() || !std::isfinite(strength))
                        throw refuse("bad strength in '" + part + "'");
                    part = trim(part.substr(0, at));
                    if (part.empty()) throw refuse("a strength with no file");
                }
                entry.loras.emplace_back(part, strength);
            }
            c.moss.full_precision.emplace(dit, std::move(entry));
        }
    }

    // [anima] — Cosmos DiT family tunables (all formerly env vars).
    if (auto* s = find_section(ini, "anima")) {
        c.anima.sage                   = get_or<bool>(*s, "sage",                   c.anima.sage);
        c.anima.fused_kernels          = get_or<bool>(*s, "fused_kernels",          c.anima.fused_kernels);
        c.anima.fused_kernels_check    = get_or<int>(*s, "fused_kernels_check",     c.anima.fused_kernels_check);
        c.anima.fp8                    = get_or<bool>(*s, "fp8",                    c.anima.fp8);
        c.anima.fp8_per_channel        = get_or<bool>(*s, "fp8_per_channel",        c.anima.fp8_per_channel);
        c.anima.fp8_protect_ffn_down   = get_or<bool>(*s, "fp8_protect_ffn_down",   c.anima.fp8_protect_ffn_down);
        c.anima.fp8_act_headroom       = get_or<double>(*s, "fp8_act_headroom",     c.anima.fp8_act_headroom);
        c.anima.fp8_dynamic_act        = get_or<bool>(*s, "fp8_dynamic_act",        c.anima.fp8_dynamic_act);
        c.anima.fp8_calib_forwards     = get_or<int>(*s, "fp8_calib_forwards",      c.anima.fp8_calib_forwards);
        c.anima.cfg_interval           = get_or<bool>(*s, "cfg_interval",           c.anima.cfg_interval);
        c.anima.fbcache                = get_or<bool>(*s, "fbcache",                c.anima.fbcache);
        c.anima.fbcache_threshold      = get_or<double>(*s, "fbcache_threshold",    c.anima.fbcache_threshold);
        c.anima.fbcache_warmup         = get_or<int>(*s, "fbcache_warmup",          c.anima.fbcache_warmup);
        c.anima.fbcache_max_consec_skips = get_or<int>(*s, "fbcache_max_consec_skips", c.anima.fbcache_max_consec_skips);
        c.anima.fbcache_taylor_order   = get_or<int>(*s, "fbcache_taylor_order",    c.anima.fbcache_taylor_order);
        if (c.anima.fbcache_taylor_order < 0 || c.anima.fbcache_taylor_order > 2)
            throw std::runtime_error("anima.fbcache_taylor_order must be 0, 1, or 2");
        if (c.anima.fbcache_threshold < 0.0)
            throw std::runtime_error("anima.fbcache_threshold must be >= 0");
    }

    // [training] — LoRA training limits and targets.
    if (auto* s = find_section(ini, "training")) {
        if (auto it = s->values.find("dir"); it != s->values.end()) c.training.dir = it->second;
        c.training.segment_steps          = get_or<int>(*s, "segment_steps",          c.training.segment_steps);
        c.training.segment_target_seconds = get_or<int>(*s, "segment_target_seconds", c.training.segment_target_seconds);
        c.training.commit_seconds         = get_or<int>(*s, "commit_seconds",         c.training.commit_seconds);
        if (c.training.commit_seconds < 5 || c.training.commit_seconds > 600)
            throw std::runtime_error("training.commit_seconds must be between 5 and 600");
        c.training.max_images             = get_or<int>(*s, "max_images",             c.training.max_images);
        c.training.dataset_max_mib        = get_or<int>(*s, "dataset_max_mib",        c.training.dataset_max_mib);
        c.training.retention_hours        = get_or<int>(*s, "retention_hours",        c.training.retention_hours);
        c.training.kernel_check           = get_or<int>(*s, "kernel_check",           c.training.kernel_check);
        c.training.kernel_selftest        = get_or<bool>(*s, "kernel_selftest",       c.training.kernel_selftest);
        c.training.group_norm_cooperative = get_or<bool>(*s, "group_norm_cooperative", c.training.group_norm_cooperative);
        c.training.adapter_kernel         = get_or<bool>(*s, "adapter_kernel",        c.training.adapter_kernel);
        c.training.fused_residual         = get_or<bool>(*s, "fused_residual",        c.training.fused_residual);
        c.training.optimizer_kernel       = get_or<bool>(*s, "optimizer_kernel",      c.training.optimizer_kernel);
        c.training.optimizer_check        = get_or<int>(*s, "optimizer_check",        c.training.optimizer_check);
        c.training.step_digest            = get_or<bool>(*s, "step_digest",           c.training.step_digest);
        c.training.cuda_graph             = get_or<bool>(*s, "cuda_graph",            c.training.cuda_graph);
        c.training.cuda_graph_shapes      = std::clamp(get_or<int>(*s, "cuda_graph_shapes", c.training.cuda_graph_shapes), 1, 64);
        c.training.cuda_graph_unmeasured_mib = std::clamp(get_or<int>(*s, "cuda_graph_unmeasured_mib", c.training.cuda_graph_unmeasured_mib), 1, 4096);
        c.training.cuda_graph_lifetime    = std::clamp(get_or<int>(*s, "cuda_graph_lifetime", c.training.cuda_graph_lifetime), 0, 1 << 20);
        c.training.plan_only              = get_or<std::string>(*s, "plan_only",             c.training.plan_only);
        if (!c.training.plan_only.empty()) {
            const auto name = c.training.plan_only.substr(0, c.training.plan_only.find('+'));
            const auto rest = c.training.plan_only.substr(name.size());
            if ((name != "whole" && name != "checkpoint" && name != "checkpoint2" && name != "checkpoint4"
                 && name != "checkpoint3of4" && name != "micro1" && name != "micro2" && name != "micro4")
                || (!rest.empty() && rest != "+graph"))
                throw std::runtime_error("training.plan_only must be whole, checkpoint, checkpoint2, checkpoint4, "
                                         "checkpoint3of4, micro1, micro2 or micro4, optionally followed by +graph");
        }
        c.training.pool_trace             = get_or<bool>(*s, "pool_trace",            c.training.pool_trace);
        c.training.pool_trace_mib         = std::clamp(get_or<int>(*s, "pool_trace_mib", c.training.pool_trace_mib), 1, 1 << 20);
        if (c.training.retention_hours < 1)
            throw std::runtime_error("training.retention_hours must be >= 1");
        if (c.training.segment_steps < 1)
            throw std::runtime_error("training.segment_steps must be >= 1");
        // A running stage is reaped after max(5 x observed p95, 1800 s); a
        // segment must finish well inside the floor.
        if (c.training.segment_target_seconds < 10 || c.training.segment_target_seconds > 600)
            throw std::runtime_error("training.segment_target_seconds must be between 10 and 600");
        if (c.training.max_images < 1 || c.training.max_images > 1000)
            throw std::runtime_error("training.max_images must be between 1 and 1000");
        if (c.training.dataset_max_mib < 1)
            throw std::runtime_error("training.dataset_max_mib must be >= 1");
    }

    // [minimax_h3] — MiniMax-H3 family tunables.
    if (auto* s = find_section(ini, "minimax_h3")) {
        c.minimax_h3.text_encoder =
            get_or<std::string>(*s, "text_encoder", c.minimax_h3.text_encoder);
        c.minimax_h3.sage = get_or<bool>(*s, "sage", c.minimax_h3.sage);
        c.minimax_h3.sage3 = get_or<bool>(*s, "sage3", c.minimax_h3.sage3);
        c.minimax_h3.vdn = get_or<bool>(*s, "vdn", c.minimax_h3.vdn);
        c.minimax_h3.vdn_dir = get_or<std::string>(*s, "vdn_dir", c.minimax_h3.vdn_dir);
        c.minimax_h3.vdn_fp8_out = get_or<bool>(*s, "vdn_fp8_out", c.minimax_h3.vdn_fp8_out);
        c.minimax_h3.vdn_split_window =
            get_or<bool>(*s, "vdn_split_window", c.minimax_h3.vdn_split_window);
        c.minimax_h3.vdn_fused_window =
            get_or<bool>(*s, "vdn_fused_window", c.minimax_h3.vdn_fused_window);
        c.minimax_h3.vdn_min_frames = get_or<int>(*s, "vdn_min_frames", c.minimax_h3.vdn_min_frames);
        if (c.minimax_h3.vdn_min_frames < 0)
            throw std::runtime_error("minimax_h3.vdn_min_frames must be >= 0");
        if (c.minimax_h3.vdn && c.minimax_h3.vdn_dir.empty())
            throw std::runtime_error("minimax_h3.vdn_dir must name a directory when vdn = true");
        c.minimax_h3.veda_models.clear();
        for (const auto& model : split_csv(get_or<std::string>(*s, "veda_models", "")))
            if (!model.empty()) c.minimax_h3.veda_models.push_back(model);
        c.minimax_h3.veda_predictor =
            get_or<std::string>(*s, "veda_predictor", c.minimax_h3.veda_predictor);
        if (!c.minimax_h3.veda_models.empty() && c.minimax_h3.veda_predictor.empty())
            throw std::runtime_error("minimax_h3.veda_predictor must name a file when veda_models lists a model");
        if (!c.minimax_h3.veda_models.empty() && c.minimax_h3.vdn)
            throw std::runtime_error("minimax_h3.veda_models and minimax_h3.vdn both replace the DiT's attention; use one");
        c.minimax_h3.upscaler = get_or<std::string>(*s, "upscaler", c.minimax_h3.upscaler);
        c.minimax_h3.refine_steps = get_or<int>(*s, "refine_steps", c.minimax_h3.refine_steps);
        c.minimax_h3.refine_sigma = get_or<double>(*s, "refine_sigma", c.minimax_h3.refine_sigma);
        if (c.minimax_h3.refine_steps < 1)
            throw std::runtime_error("minimax_h3.refine_steps must be >= 1");
        if (!(c.minimax_h3.refine_sigma > 0.0 && c.minimax_h3.refine_sigma < 1.0))
            throw std::runtime_error("minimax_h3.refine_sigma must be above 0 and below 1");
        c.minimax_h3.two_pass_above_pixels =
            get_or<double>(*s, "two_pass_above_pixels", c.minimax_h3.two_pass_above_pixels);
        if (!(c.minimax_h3.two_pass_above_pixels > 0.0))
            throw std::runtime_error("minimax_h3.two_pass_above_pixels must be above 0");
        c.minimax_h3.text_cache_entries =
            get_or<int>(*s, "text_cache_entries", c.minimax_h3.text_cache_entries);
        if (c.minimax_h3.text_cache_entries < 0)
            throw std::runtime_error("minimax_h3.text_cache_entries must be >= 0");
        c.minimax_h3.stream_text_encoder =
            get_or<bool>(*s, "stream_text_encoder", c.minimax_h3.stream_text_encoder);
        c.minimax_h3.text_prefetch_depth =
            get_or<int>(*s, "text_prefetch_depth", c.minimax_h3.text_prefetch_depth);
        if (c.minimax_h3.text_prefetch_depth < 1)
            throw std::runtime_error("minimax_h3.text_prefetch_depth must be >= 1");
        c.minimax_h3.attn_profile =
            get_or<bool>(*s, "attn_profile", c.minimax_h3.attn_profile);
        c.minimax_h3.attn_profile_block =
            get_or<int>(*s, "attn_profile_block", c.minimax_h3.attn_profile_block);
        c.minimax_h3.attn_window =
            get_or<int>(*s, "attn_window", c.minimax_h3.attn_window);
        if (c.minimax_h3.attn_window < 0)
            throw std::runtime_error("minimax_h3.attn_window must be >= 0");
        c.minimax_h3.fbcache = get_or<bool>(*s, "fbcache", c.minimax_h3.fbcache);
        c.minimax_h3.fbcache_threshold =
            get_or<double>(*s, "fbcache_threshold", c.minimax_h3.fbcache_threshold);
        c.minimax_h3.fbcache_warmup =
            get_or<int>(*s, "fbcache_warmup", c.minimax_h3.fbcache_warmup);
        c.minimax_h3.fbcache_max_consec_skips =
            get_or<int>(*s, "fbcache_max_consec_skips", c.minimax_h3.fbcache_max_consec_skips);
        c.minimax_h3.fbcache_taylor_order =
            get_or<int>(*s, "fbcache_taylor_order", c.minimax_h3.fbcache_taylor_order);
        if (c.minimax_h3.fbcache_taylor_order < 0 || c.minimax_h3.fbcache_taylor_order > 2)
            throw std::runtime_error("minimax_h3.fbcache_taylor_order must be 0, 1, or 2");
        if (c.minimax_h3.fbcache_threshold < 0.0)
            throw std::runtime_error("minimax_h3.fbcache_threshold must be >= 0");
        if (c.minimax_h3.fbcache_warmup < 0)
            throw std::runtime_error("minimax_h3.fbcache_warmup must be >= 0");
        if (c.minimax_h3.fbcache_max_consec_skips < 0)
            throw std::runtime_error("minimax_h3.fbcache_max_consec_skips must be >= 0");
    }

    // [ltx] — LTX-2.3 (video) family tunables.
    if (auto* s = find_section(ini, "ltx")) {
        c.ltx.cuda_graph = get_or<bool>(*s, "cuda_graph", c.ltx.cuda_graph);
        c.ltx.sage       = get_or<bool>(*s, "sage", c.ltx.sage);
        c.ltx.eta              = get_or<double>(*s, "eta", c.ltx.eta);
        c.ltx.audio            = get_or<bool>(*s, "audio", c.ltx.audio);
        c.ltx.sched_base_shift = get_or<double>(*s, "sched_base_shift", c.ltx.sched_base_shift);
        c.ltx.sched_max_shift  = get_or<double>(*s, "sched_max_shift",  c.ltx.sched_max_shift);
        c.ltx.sched_terminal   = get_or<double>(*s, "sched_terminal",   c.ltx.sched_terminal);
        c.ltx.sched_stretch    = get_or<bool>(*s, "sched_stretch",      c.ltx.sched_stretch);
        c.ltx.upsampler        = get_or<std::string>(*s, "upsampler",   c.ltx.upsampler);
        c.ltx.fbcache                  = get_or<bool>(*s, "fbcache", c.ltx.fbcache);
        c.ltx.fbcache_threshold        = get_or<double>(*s, "fbcache_threshold", c.ltx.fbcache_threshold);
        c.ltx.fbcache_warmup           = get_or<int>(*s, "fbcache_warmup", c.ltx.fbcache_warmup);
        c.ltx.fbcache_max_consec_skips = get_or<int>(*s, "fbcache_max_consec_skips", c.ltx.fbcache_max_consec_skips);
        c.ltx.fbcache_taylor_order     = get_or<int>(*s, "fbcache_taylor_order", c.ltx.fbcache_taylor_order);
    }

    if (auto* s = find_section(ini, "scheduler")) {
        // (legacy Σweight scoring knobs removed — placement is value()-argmax now)
        c.scheduler.metadata_ttl_seconds =
            get_or<int>(*s, "metadata_ttl_seconds", c.scheduler.metadata_ttl_seconds);
        c.scheduler.job_stall_deadline_seconds =
            get_or<int>(*s, "job_stall_deadline_seconds",
                        c.scheduler.job_stall_deadline_seconds);
        c.scheduler.cpu_bake_slots =
            get_or<int>(*s, "cpu_bake_slots", c.scheduler.cpu_bake_slots);
        c.scheduler.bake_backend =
            get_or<std::string>(*s, "bake_backend", c.scheduler.bake_backend);
        c.scheduler.cpu_load_slots =
            get_or<int>(*s, "cpu_load_slots", c.scheduler.cpu_load_slots);
        c.scheduler.overprovision_slots =
            get_or<int>(*s, "overprovision_slots", c.scheduler.overprovision_slots);
        c.scheduler.plan_trace_dir = get_or<std::string>(*s, "plan_trace_dir", c.scheduler.plan_trace_dir);
        c.scheduler.use_predicted_free_ms = get_or<bool>(
            *s, "use_predicted_free_ms", c.scheduler.use_predicted_free_ms);
        c.scheduler.cold_claim_refuse = get_or<bool>(
            *s, "cold_claim_refuse", c.scheduler.cold_claim_refuse);
        // SLA force budgets (ms): wait at which premium/free forces placement (no premium > 2 min,
        // no free > 5 min by default). Applied to the urgency broker at startup.
        c.scheduler.urgency_premium_budget_ms =
            get_or<double>(*s, "urgency_premium_budget_ms", c.scheduler.urgency_premium_budget_ms);
        c.scheduler.urgency_free_budget_ms =
            get_or<double>(*s, "urgency_free_budget_ms", c.scheduler.urgency_free_budget_ms);
    }

    for (auto [name, sptr] : find_sections_with_prefix(ini, "GPU-")) {
        const Section& s = *sptr;
        GpuConfig g;
        g.uuid     = name;     // includes the "GPU-" prefix to match cudaDeviceGetUuid
        g.name     = get_or<std::string>(s, "name", "");
        g.enabled  = get_or<bool>(s, "enabled", true);
        const auto role_str = get_or<std::string>(s, "role", "mixed");
        if      (role_str == "primary") g.role = GpuRole::Primary;
        else if (role_str == "aux")     g.role = GpuRole::Aux;
        else if (role_str == "mixed")   g.role = GpuRole::Mixed;
        else {
            spdlog::warn("config: [{}]: unknown role '{}' (using 'mixed')", name, role_str);
            g.role = GpuRole::Mixed;
        }
        for (const auto& m : split_csv(get_or<std::string>(s, "pinned", ""))) {
            g.pinned_models.insert(m);
        }
        for (const auto& m : split_csv(get_or<std::string>(s, "preload", ""))) {
            if (g.pinned_models.count(m)) {
                // Pinned implies preload (load at startup) plus never-evict.
                // Avoid double-loading by skipping the duplicate.
                continue;
            }
            g.preload_models.insert(m);
        }
        // Hard-error on the retired `capabilities` key. The user knows
        // exactly which file to edit (this is a single-installation
        // daemon, not a fleet of generic boxes), so a clean break is
        // worth more than a deprecation warning that nobody reads.
        if (s.values.count("capabilities") > 0) {
            throw std::runtime_error(
                "[" + name + "]: 'capabilities' is retired. Replace with "
                "allow_ops/deny_ops + allow_models/deny_models lists. See "
                "conf/foxburrow.ini.example for the new syntax.");
        }
        // allow_ops / deny_ops — expand groups now, validate against
        // the canonical op list. Unknown names hard-error.
        for (const auto& t : split_csv(get_or<std::string>(s, "allow_ops", ""))) {
            g.allow_ops.insert(t);
        }
        for (const auto& t : split_csv(get_or<std::string>(s, "deny_ops", ""))) {
            g.deny_ops.insert(t);
        }
        // deny_stages — raw stage op_tags, NOT canonicalised and NOT expanded.
        for (const auto& t : split_csv(get_or<std::string>(s, "deny_stages", ""))) {
            g.deny_stages.insert(t);
        }
        for (const auto& t : split_csv(get_or<std::string>(s, "resident_stages", "")))
            g.resident_stages.insert(t);
        for (const auto& t : split_csv(get_or<std::string>(s, "stream_when_best", ""))) {
            // (the stages whose streamed plans are gated: ltx_resource_plan.cpp)
            if (t != "ltx_dit_sample")
                throw std::runtime_error("[" + name + "] stream_when_best names '" + t
                    + "': only ltx_dit_sample can stream when best");
            if (g.resident_stages.count(t))
                throw std::runtime_error("[" + name + "] names '" + t
                    + "' in both resident_stages and stream_when_best");
            g.stream_when_best.insert(t);
        }
        for (const auto& t : split_csv(get_or<std::string>(s, "prefer_stages", "")))
            g.prefer_stages.insert(t);
        for (const auto& t : split_csv(get_or<std::string>(s, "prefer_engines", "")))
            g.prefer_engines.insert(t);
        for (const auto& t : split_csv(get_or<std::string>(s, "prefer_models", "")))
            g.prefer_models.insert(t);
        // deny_capabilities — hard subtraction applied after compute_derived_caps
        // builds the cap set. Validated against the canonical capability list so
        // typos hard-error instead of silently allowing the cap through.
        for (const auto& cap : split_csv(get_or<std::string>(s, "deny_capabilities", ""))) {
            // RETIRED, not unknown. Denying a family that no longer exists is
            // harmless in intent, and telling the operator it is a typo sends
            // them looking for a spelling mistake in a line that was correct
            // when they wrote it. Name the removal and the fix instead.
            if (cap == "wan") {
                throw std::runtime_error(
                    "[" + name + "]: deny_capabilities names 'wan', which was "
                    "REMOVED with the Wan family. Delete the token -- there is "
                    "nothing left to deny. Also drop any [wan] section, "
                    "[dirs] wan, [tokenizers] umt5, and 'wan' in a [cache-N] "
                    "types list.");
            }
            if (retired_config_name(cap, "[" + name + "] deny_capabilities")) continue;
            // (the word as the file has it: exact, as it always was)
            const auto denied = capability_from_wire(cap);
            if (!denied || !known_capabilities().count(*denied)) {
                // Built FROM known_capabilities() rather than restated. The
                // hardcoded list had drifted: it omitted five capabilities the
                // code accepts, so an operator using a valid one was told it was
                // unknown. A message that enumerates a set it does not own will
                // always drift eventually.
                std::string known;
                for (const auto& k : known_capabilities()) {
                    if (!known.empty()) known += ", ";
                    known += to_wire(k);
                }
                throw std::runtime_error(
                    "[" + name + "]: deny_capabilities contains unknown capability '"
                    + cap + "'. Known: " + known);
            }
            g.deny_capabilities.insert(*denied);
        }
        for (const auto& cap : split_csv(get_or<std::string>(s, "allow_capabilities", ""))) {
            const auto allowed = capability_from_wire(cap);
            if (!allowed || !opt_in_capabilities().count(*allowed)) {
                std::string known;
                for (const auto& k : opt_in_capabilities()) {
                    if (!known.empty()) known += ", ";
                    known += to_wire(k);
                }
                throw std::runtime_error(
                    "[" + name + "]: allow_capabilities contains '" + cap
                    + "', which is not an opt-in capability. Opt-in capabilities: " + known);
            }
            g.allow_capabilities.insert(*allowed);
        }
        expand_op_gates(g);
        compute_derived_caps(g);
        // allow_models / deny_models — store raw; model groups need the
        // registry, so finalization happens later via
        // apply_gpu_model_gates() once registry::start() has run.
        for (const auto& m : split_csv(get_or<std::string>(s, "allow_models", ""))) {
            g.allow_models.insert(m);
        }
        for (const auto& m : split_csv(get_or<std::string>(s, "deny_models", ""))) {
            g.deny_models.insert(m);
        }
        g.batch_window_ms       = get_opt_int(s, "batch_window_ms");
        if (g.batch_window_ms) *g.batch_window_ms = std::max(0, *g.batch_window_ms);
        g.batch_max             = get_opt_int(s, "batch_max");
        if (g.batch_max) *g.batch_max = std::clamp(*g.batch_max, 1, 16);
        g.vae_tile_batch        = get_opt_int(s, "vae_tile_batch");
        // Per-card: may the LTX video decode TILE, or must it evict until an
        // untiled decode fits? Default (from [defaults]) is evict.
        g.max_parallel          = parse_max_parallel(s, name);
        g.upscale_tile_batch    = get_opt_int(s, "upscale_tile_batch");
        g.text_embed_batch_tokens = get_opt_int(s, "text_embed_batch_tokens");
        if (g.text_embed_batch_tokens) check_text_embed_batch_tokens(name, *g.text_embed_batch_tokens);
        g.cudnn_workspace_mib   = get_opt_int(s, "cudnn_workspace_mib");
        g.prefetch_depth        = get_opt_int(s, "prefetch_depth");
        g.max_input_edge        = get_opt_int(s, "max_input_edge");
        g.max_output_edge       = get_opt_int(s, "max_output_edge");
        g.overprovision_resident = get_opt_int(s, "overprovision_resident");
        g.overprovision_cold    = get_opt_int(s, "overprovision_cold");
        g.parallel_stages       = std::max(1, get_or<int>(s, "parallel_stages", 1));
        g.llm_context           = get_or<int>(s, "llm_context", static_cast<int>(g.llm_context));
        g.llm_slots             = get_or<int>(s, "llm_slots", g.llm_slots);
        if (g.llm_context < 1024 || g.llm_slots < 1 || g.llm_slots > 256)
            throw std::runtime_error("[" + name + "]: llm_context must be at least 1024 and llm_slots 1..256");
        c.gpus.push_back(std::move(g));
    }

    validate_numeric_ranges(c);
    return c;
}

std::filesystem::path resolve_vae_path(const std::string& name_or_path,
                                       const std::filesystem::path& vaes_dir)
{
    if (name_or_path.empty()) return {};
    std::filesystem::path p(name_or_path);
    // Path-shaped values (absolute or contain a separator) are taken as-is.
    // Anything else is treated as a stem under the configured vaes dir.
    if (p.is_absolute() || name_or_path.find('/') != std::string::npos) {
        return p;
    }
    if (vaes_dir.empty()) return {};
    return vaes_dir / (name_or_path + ".safetensors");
}

namespace {
std::mutex             g_reload_mu;
ReloadHandler          g_reload_handler;
}  // namespace

void register_reload_handler(ReloadHandler h) {
    std::lock_guard lk(g_reload_mu);
    g_reload_handler = std::move(h);
}

std::vector<std::string> trigger_reload() {
    ReloadHandler h;
    {
        std::lock_guard lk(g_reload_mu);
        h = g_reload_handler;
    }
    if (!h) return {};
    // SERIALISE the handler itself (its own mutex, not g_reload_mu, so a
    // register during a reload cannot deadlock): the header's contract says
    // the reload runs under a lock, and two concurrent /admin/reload_config
    // requests were running it in parallel against the same live objects.
    static std::mutex run_mu;
    std::lock_guard run_lk(run_mu);
    return h();
}

}  // namespace foxburrow
