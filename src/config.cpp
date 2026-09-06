#include <cstring>
#include "foxburrow/config.hpp"

#include "foxburrow/model_registry.hpp"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace foxburrow {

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
        "tag", "bgremove", "vlm_caption",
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
        // Single-op groups so users can write "tag" / "bgremove" / "caption"
        // in their ops list and have it Just Work (the canonical op tag
        // for caption is vlm_caption).
        {"tag",        {"tag"}},
        {"bgremove",   {"bgremove"}},
        {"caption",    {"vlm_caption"}},
    };
    return groups;
}

std::map<std::string, std::set<std::string>>
model_groups_for(const ModelRegistry& registry) {
    std::map<std::string, std::set<std::string>> out;
    // Walk discovered checkpoints by kind.
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::SDXLCheckpoint)) {
        out["sdxl_checkpoints"].insert(e.name);
        // Sub-component aliases. Listing the checkpoint label covers all
        // sub-components implicitly (see gpu_allows_model below), so
        // sdxl_checkpoints expansion only needs the bare label.
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::SD15Checkpoint)) {
        out["sd15_checkpoints"].insert(e.name);
    }
    // Z-Image components (one entry per ModelKind: DiT, VAE, TextEncoder).
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::ZImageDiT)) {
        out["zimage_components"].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::ZImageVAE)) {
        out["zimage_components"].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::ZImageTextEncoder)) {
        out["zimage_components"].insert(e.name);
    }
    // Flux2 components (klein-9b-kv: DiT + BFL AE + Qwen3-8B).
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::Flux2DiT)) {
        out["flux2_components"].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::Flux2VAE)) {
        out["flux2_components"].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::Flux2TextEncoder)) {
        out["flux2_components"].insert(e.name);
    }
    // Anima components (Cosmos-Predict2-2B: DiT + Qwen-Image VAE + Qwen3-0.6B).
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::AnimaDiT)) {
        out["anima_components"].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::AnimaVAE)) {
        out["anima_components"].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::AnimaTextEncoder)) {
        out["anima_components"].insert(e.name);
    }
    // LTX-2.3 components (DiT + Gemma 3 12B + text projection + TAE). The DiT
    // goes in FIRST because the bot picks FirstOrDefault() from this set as the
    // checkpoint name to request.
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::LtxDiT)) {
        out["ltx_components"].insert(e.name);
        // ...and again under a DiT-only key. The bot names ONE checkpoint per
        // video job and takes the first element of the set it is given; these
        // sets are sorted, so a mixed bag would hand it "gemma_3_12B_it_..."
        // (which sorts before "ltx-2.3-...") as the checkpoint to generate with.
        out["ltx_checkpoints"].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::LtxTextEncoder)) {
        out["ltx_components"].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::LtxTextProjection)) {
        out["ltx_components"].insert(e.name);
    }
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::LtxTAE)) {
        out["ltx_components"].insert(e.name);
    }
    // MiniMax-H3 components. Same DiT-first rule as LTX: the bot takes the first
    // element of a sorted set as the checkpoint to request, so the DiT gets its
    // own key or a text-encoder name would win the sort.
    for (const auto& e : registry.list_checkpoints_of_kind(ModelKind::H3DiT)) {
        out["h3_components"].insert(e.name);
        out["h3_checkpoints"].insert(e.name);
    }
    for (auto k : {ModelKind::H3TextEncoder, ModelKind::H3VideoVAE, ModelKind::H3AudioVAE}) {
        for (const auto& e : registry.list_checkpoints_of_kind(k))
            out["h3_components"].insert(e.name);
    }
    // LoRAs come from list_loras_of_arch, NOT list_checkpoints_of_kind: the
    // latter walks ckpt_by_lname_, and a LoRA is never in that map (scan_directory
    // routes kind==LoRA to lora_by_lname_, and process_entry erases the checkpoint
    // entry when it reclassifies). Asking for ModelKind::LoRA there always returned
    // nothing, so `out["loras"]` was never created — expand_into then kept the
    // literal token and warned "not a known model or group", which made
    // `deny_models = loras` deny nothing and `allow_models = loras` deny EVERYTHING.
    // conf/foxburrow.ini.example ships both spellings.
    for (const auto& e : registry.list_loras_of_arch("")) {
        out["loras"].insert(e.name);
    }
    // Cache-discovered models (upscalers/taggers/bgremovers/vlms/
    // standalone_vaes) live in their own caches and directories, not in the
    // ModelRegistry, so this function cannot see them. They arrive through
    // finalize_gpu_model_gates()'s `extra_groups` argument, which
    // Dispatcher::finalize_model_gates() fills from the global caches and the
    // configured vlm/vaes dirs. Do NOT reach for the global caches here: this
    // function takes only a registry precisely so it stays testable and
    // side-effect-free.
    return out;
}

// Map a STAGE op_tag onto the canonical leaf op it actually executes.
//
// allow_ops/deny_ops are written in the leaf vocabulary (known_op_tags: vae_decode,
// unet_sample, ...) and expand_op_gates REJECTS anything else at startup. But the
// scheduler gates stages by their op_tag — "sdxl_vae_decode_final", "anima_dit_sample"
// — which are a DIFFERENT namespace and never string-match a leaf. The result was that
// per-GPU op gating did nothing at all for the entire stage path:
//   • deny_ops = unet_sample silently did NOT stop sdxl_denoise_base, and
//   • any non-empty allow_ops denied EVERY stage, bricking the card.
// Only atomic job kinds (tag/caption/upscale/bgremove) worked, via main.cpp's kindop
// table. Normalising here fixes both directions for every caller, so no call site can
// bypass it. Returns "" for structural stages (load/bake/init_latent/finalize) that
// execute no gated operator — those stay ungated so a restricted card can still finish
// a DAG it legitimately holds.
std::string canonical_gate_op(const std::string& op_tag) {
    // Identity for the leaf vocabulary — keeps compute_derived_caps' allows({...})
    // probes and any already-canonical caller working unchanged.
    if (known_op_tags().count(op_tag) > 0) return op_tag;

    std::string s = op_tag;
    for (const char* fam : {"sdxl_", "sd15_", "zimage_", "flux2_", "anima_"}) {
        const std::size_t n = std::char_traits<char>::length(fam);
        if (s.size() > n && s.compare(0, n, fam) == 0) { s = s.substr(n); break; }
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

    // CAPABILITY FENCE — the family's own stages, gated on the RAW tag.
    //
    // Without this, deny_capabilities stops a card being ADVERTISED for a family
    // but does not stop that family's work landing on it. canonical_gate_op
    // deliberately collapses every family's denoise into "unet_sample", so
    // deny_ops cannot express "no anima, yes sdxl" -- and with all-stage
    // mobility the placer puts the stage wherever it fits.
    //
    // MEASURED, not theoretical: a 4070S configured `deny_capabilities = anima`
    // ran anima_dit_sample TWICE (1561 ms on gpu-0) while the slot table
    // advertised anima total=1 for the other card. Three "anima total=1" jobs
    // therefore ran concurrently across two cards. That is also why a 12 GiB
    // card was loading a family deliberately confined to the 32 GiB one.
    //
    // Gated on capabilities_derived (the RESOLVED set) rather than
    // deny_capabilities, so an allow_ops-shaped config fences correctly too.
    // Skipped while that set is still empty: compute_derived_caps builds it by
    // probing this function, and although it only ever probes LEAF tags
    // ("unet_sample"), never a family-prefixed one, an empty-set no-op makes the
    // ordering safe by construction rather than by that coincidence.
    if (!g.capabilities_derived.empty()) {
        for (const char* fam : {"sdxl_", "sd15_", "zimage_", "flux2_",
                                "anima_", "ltx_", "h3_"}) {
            const std::size_t n = std::char_traits<char>::length(fam);
            if (op_tag.size() > n && op_tag.compare(0, n, fam) == 0) {
                if (!gpu_has_capability(g, std::string(fam, n - 1))) return false;
                break;
            }
        }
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
        struct AuxCap { const char* leaf; const char* cap; };
        static constexpr AuxCap kAux[] = {
            {"esrgan",      "upscale"},
            {"bgremove",    "bgremove"},
            {"vlm_caption", "vlm"},
            {"tag",         "tag"},
        };
        for (const auto& a : kAux) {
            if (op_tag != a.leaf) continue;
            if (g.deny_capabilities.count(a.cap) > 0) return false;
            // `tag`/`tags` are inserted from ONE gate but erased as exact
            // strings, so an operator who denied only the plural still got the
            // singular. Honour either spelling rather than leaving that
            // asymmetry to bite on the placement path too.
            if (std::strcmp(a.cap, "tag") == 0 && g.deny_capabilities.count("tags") > 0)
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

void expand_op_gates(GpuConfig& g) {
    const auto& groups = op_groups();
    const auto& known  = known_op_tags();
    auto expand_into = [&](std::set<std::string>& s, const char* which) {
        std::set<std::string> expanded;
        for (const auto& tok : s) {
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
        g.capabilities_derived.insert("sdxl");
        g.capabilities_derived.insert("zimage");
        // Z-Image hires is a single-pass generate at the upscaled target
        // resolution (no separate ESRGAN+re-denoise pass), so it needs no
        // ops beyond the base Z-Image set — derive it alongside "zimage".
        // Advertised so the bot routes hires jobs here and deny_capabilities
        // can gate it per-card.
        g.capabilities_derived.insert("zimage_hires");
        // Flux2 shares the same op-set as Z-Image (text_encode, dit_sample,
        // vae_decode). A worker that runs Z-Image runs Flux2 by default —
        // operators can still deny it explicitly per-GPU.
        g.capabilities_derived.insert("flux2");
        // Anima (Cosmos-Predict2-2B) shares the same op-set (text_encode,
        // dit_sample, vae_decode). A worker that runs Z-Image runs Anima by
        // default; deny per-GPU with deny_capabilities = anima.
        g.capabilities_derived.insert("anima");
        g.capabilities_derived.insert("anima_hires");
        if (allows({"vae_encode", "esrgan", "bicubic"})) {
            g.capabilities_derived.insert("sdxl_hires");
            g.capabilities_derived.insert("flux2_hires");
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
        g.capabilities_derived.insert("ltx");
    }
    // MiniMax-H3. Needs vae_encode as well as the LTX leaf set: fl2va conditions
    // on PIXEL keyframes, so a card that cannot run the encoder cannot run this
    // family at all — unlike LTX, which is text-to-video here.
    if (allows({"clip_l_encode", "unet_sample", "vae_encode", "vae_decode",
                "video_encode"})) {
        g.capabilities_derived.insert("h3");
    }
    // SD15 is a documented PLACEHOLDER — no SD15Pipeline ships (the dispatcher pipeline factory has only
    // SDXL/ZImage/Flux2; model.hpp: SD15 "not hosted on burrows today"). Deriving the sd15 cap from the
    // op-set advertised a family the daemon can't run, so the bot routed SD15 jobs (e.g. EasyFluffV11.2)
    // here and they failed at the runner with "no pipeline for family sd15". Don't advertise what we
    // can't execute. RE-ENABLE this block when SD15Pipeline lands in the dispatcher factory.
    // if (allows({"clip_l_encode", "unet_sample", "vae_decode"})) {
    //     g.capabilities_derived.insert("sd15");
    //     if (allows({"vae_encode", "esrgan", "bicubic"})) {
    //         g.capabilities_derived.insert("sd15_hires");
    //     }
    // }
    if (gpu_allows_op(g, "esrgan"))      g.capabilities_derived.insert("upscale");
    if (gpu_allows_op(g, "tag"))         g.capabilities_derived.insert("tag");
    if (gpu_allows_op(g, "tag"))         g.capabilities_derived.insert("tags"); // legacy plural
    if (gpu_allows_op(g, "bgremove"))    g.capabilities_derived.insert("bgremove");
    if (gpu_allows_op(g, "vlm_caption")) g.capabilities_derived.insert("vlm");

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
    for (const char* fam : {"sdxl", "sd15", "zimage", "flux2", "anima"}) {
        if (!g.capabilities_derived.count(fam))
            g.capabilities_derived.erase(std::string(fam) + "_hires");
    }
}

bool gpu_has_capability(const GpuConfig& g, const std::string& cap) {
    return g.capabilities_derived.count(cap) > 0;
}

const std::set<std::string>& known_capabilities() {
    static const std::set<std::string> caps = {
        "sdxl", "sdxl_hires",
        "sd15", "sd15_hires",
        "zimage", "zimage_hires",
        "flux2", "flux2_hires",
        "anima", "anima_hires",
        "ltx", "h3",
        "upscale", "tag", "tags", "bgremove", "vlm",
    };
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
const std::set<std::string>& conditional_capabilities() {
    static const std::set<std::string> caps = { "h3" };
    return caps;
}

const std::set<std::string>& slot_capabilities() {
    static const std::set<std::string> caps = {
        "sdxl", "sdxl_hires",
        "sd15", "sd15_hires",
        "zimage", "zimage_hires",
        "flux2", "flux2_hires",
        "anima", "anima_hires",
        "ltx", "h3",
        "upscale", "bgremove", "vlm",
    };
    return caps;
}

const std::set<std::string>& main_lane_generate_families() {
    // Keep in sync with the hires-cleanup family list in finalize_gpu_capabilities.
    static const std::set<std::string> fams = {
        "sdxl", "sd15", "zimage", "flux2", "anima", "ltx", "h3",
    };
    return fams;
}

const std::set<std::string>& main_lane_other_capabilities() {
    static const std::set<std::string> caps = { "upscale", "bgremove", "vlm" };
    return caps;
}

bool has_main_lane_generate_family(const std::set<std::string>& caps) {
    for (const auto& f : main_lane_generate_families())
        if (caps.count(f)) return true;
    return false;
}

bool has_main_lane_capability(const std::set<std::string>& caps) {
    if (has_main_lane_generate_family(caps)) return true;
    for (const auto& c : main_lane_other_capabilities())
        if (caps.count(c)) return true;
    return false;
}

void finalize_gpu_model_gates(
    GpuConfig& g, const ModelRegistry& registry,
    const std::map<std::string, std::set<std::string>>& extra_groups,
    bool warn)
{
    auto groups = model_groups_for(registry);
    // Fold in the non-registry rosters (upscalers/taggers/bgremovers/vlms/
    // standalone_vaes). Merge rather than assign: a name discovered by both
    // sources should not drop half its members.
    for (const auto& [name, members] : extra_groups) {
        groups[name].insert(members.begin(), members.end());
    }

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

    if (g.capabilities_derived.count("h3")
        && registry.list_checkpoints_of_kind(ModelKind::H3DiT).empty()) {
        g.capabilities_derived.erase("h3");
        if (warn) {
            spdlog::info("gpu '{}': not advertising 'h3' — the op-set allows it but "
                         "no MiniMax-H3 DiT is installed ([dirs] h3)", g.name);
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
        for (const auto& tok : raw) {
            auto git = groups.find(tok);
            if (git != groups.end()) {
                for (const auto& m : git->second) expanded.insert(m);
                continue;
            }
            // Bare label — accept verbatim. Validation against the
            // upscaler/tagger/bgremover/vlm caches happens at startup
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
        if (!warn) return;
        for (const auto& m : s) {
            if (groups.count(m) > 0) continue;
            const auto dot = m.find('.');
            const std::string base = (dot != std::string::npos)
                ? m.substr(0, dot) : m;
            const bool known =
                registry.find_checkpoint(base).has_value()
                || registry.find_lora(base).has_value();
            if (!known) {
                spdlog::warn("[GPU-{}] {}: '{}' is not a known model or group",
                             g.uuid, which, m);
            }
        }
    };
    expand_into(g.allow_models, g.allow_models_raw, "allow_models");
    expand_into(g.deny_models,  g.deny_models_raw,  "deny_models");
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

std::string to_lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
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

bool parse_bool(const std::string& v) {
    auto lv = to_lower(trim(v));
    return lv == "true" || lv == "yes" || lv == "1" || lv == "on";
}

int parse_int(const std::string& v) {
    return std::stoi(trim(v));
}

// STRICT (round-6 audit): get_or<double> used to swallow every stod failure
// and hand back the compiled default, so `sched_base_shift = O.80` booted
// clean on the wrong ladder — the silent-default failure this parser exists
// to prevent. Whole value must parse; names the key in the error.
double parse_double(const std::string& key, const std::string& v) {
    const std::string s = trim(v);
    std::size_t pos = 0;
    double d = 0.0;
    try {
        d = std::stod(s, &pos);
    } catch (const std::exception&) {
        throw std::runtime_error("config: '" + key + "' expects a number, got '" + v + "'");
    }
    if (pos != s.size())
        throw std::runtime_error("config: '" + key + "' expects a number, got '" + v + "'");
    return d;
}

using Section = std::unordered_map<std::string, std::string>;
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
        if (!current_section.empty() || !current.empty()) {
            ini.emplace_back(current_section, std::move(current));
            current.clear();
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
        current[k] = v;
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
    auto it = s.find(key);
    return (it == s.end()) ? std::move(fallback) : it->second;
}
template <>
int get_or<int>(const Section& s, const std::string& key, int fallback) {
    auto it = s.find(key);
    return (it == s.end()) ? fallback : parse_int(it->second);
}
template <>
bool get_or<bool>(const Section& s, const std::string& key, bool fallback) {
    auto it = s.find(key);
    return (it == s.end()) ? fallback : parse_bool(it->second);
}
template <>
double get_or<double>(const Section& s, const std::string& key, double fallback) {
    auto it = s.find(key);
    if (it == s.end()) return fallback;
    return parse_double(key, it->second);
}

std::optional<int> get_opt_int(const Section& s, const std::string& key) {
    auto it = s.find(key);
    if (it == s.end()) return std::nullopt;
    return parse_int(it->second);
}

std::optional<bool> get_opt_bool(const Section& s, const std::string& key) {
    auto it = s.find(key);
    if (it == s.end()) return std::nullopt;
    return parse_bool(it->second);
}

// `max_parallel = ltx:1, anima:2` -> {{"ltx",1},{"anima",2}}.
//
// An absent key yields an EMPTY map, which means "no type is capped" — every
// type then inherits parallel_stages. That is deliberately different from a
// cap of 1: absence is "no opinion", not "one at a time".
std::map<std::string, int> parse_max_parallel(const Section& s,
                                              const std::string& where) {
    std::map<std::string, int> out;
    auto it = s.find("max_parallel");
    if (it == s.end()) return out;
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
        const int n = parse_int(val);
        if (n < 0) {
            throw std::runtime_error(
                "config: [" + where + "] max_parallel " + key +
                " must be >= 0 (0 disables the type on this card)");
        }
        out[key] = n;
    }
    return out;
}

}  // namespace

Config load_config_from_ini(const std::filesystem::path& path) {
    auto ini = parse_ini(path);
    Config c;

    if (auto* s = find_section(ini, "server")) {
        c.server.address        = get_or<std::string>(*s, "address",        c.server.address);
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
        if (auto it = s->find("cache"); it != s->end()) c.dirs.cache = it->second;
        if (auto it = s->find("checkpoints"); it != s->end()) c.dirs.checkpoints = it->second;
        if (auto it = s->find("loras");       it != s->end()) c.dirs.loras       = it->second;
        if (auto it = s->find("zimage");      it != s->end()) c.dirs.zimage      = it->second;
        if (auto it = s->find("flux2");       it != s->end()) c.dirs.flux2       = it->second;
        if (auto it = s->find("anima");       it != s->end()) c.dirs.anima       = it->second;
        if (auto it = s->find("ltx");         it != s->end()) c.dirs.ltx         = it->second;
        if (auto it = s->find("h3");          it != s->end()) c.dirs.h3          = it->second;
        if (auto it = s->find("upscalers");   it != s->end()) c.dirs.upscalers   = it->second;
        if (auto it = s->find("taggers");     it != s->end()) c.dirs.taggers     = it->second;
        if (auto it = s->find("bgremovers");  it != s->end()) c.dirs.bgremovers  = it->second;
        if (auto it = s->find("vlm");         it != s->end()) c.dirs.vlm         = it->second;
        if (auto it = s->find("vaes");        it != s->end()) c.dirs.vaes        = it->second;
        c.dirs.reconcile_minutes = get_or<int>(*s, "reconcile_minutes", c.dirs.reconcile_minutes);
    }

    if (auto* s = find_section(ini, "vae")) {
        c.vae.sdxl   = get_or<std::string>(*s, "sdxl",   "");
        c.vae.sd15   = get_or<std::string>(*s, "sd15",   "");
        c.vae.zimage = get_or<std::string>(*s, "zimage", "");
        // audit: to_lower so case variants (BF16/Fp16) normalize instead of hard-erroring at startup;
        // the stored value is the canonical lowercase form.
        c.vae.standalone_dtype = to_lower(
            get_or<std::string>(*s, "standalone_dtype", c.vae.standalone_dtype));
        c.vae.embedded_dtype = to_lower(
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
        if (auto it = s->find("clip");  it != s->end()) c.tokenizers.clip  = it->second;
        if (auto it = s->find("qwen3"); it != s->end()) c.tokenizers.qwen3 = it->second;
        if (auto it = s->find("t5");    it != s->end()) c.tokenizers.t5    = it->second;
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
        if (!ModelType::parse(tname)) {
            throw std::runtime_error("config: [" + name + "] names an unknown type '" +
                                     tname + "'");
        }
        TypePolicy tp;
        tp.evict_priority = get_or<double>(*sptr, "evict_priority", tp.evict_priority);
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
            if (s->find(dead) != s->end()) {
                throw std::runtime_error(
                    std::string("config: [caches] ") + dead + " is RETIRED — the file "
                    "caches it bounded are gone. Host budgets are now [cache-N] "
                    "size_gib. Remove this key.");
            }
        }
        // fp8_disk_cache_gib: absent leaves the struct's -1, which means OFF.
        // See the comment on the field for why this one has no built-in size.
        c.caches.fp8_disk_cache_gib =
            get_or<int>(*s, "fp8_disk_cache_gib", c.caches.fp8_disk_cache_gib);
        if (c.caches.fp8_disk_cache_gib < -1) {
            throw std::runtime_error(
                "config: [caches] fp8_disk_cache_gib = " +
                std::to_string(c.caches.fp8_disk_cache_gib) +
                " is not a size. Use -1 (or omit the key) to disable, 0 for no "
                "limit, or a positive number of GiB.");
        }
        c.caches.sdxl_baked_evict_priority =
            get_or<double>(*s, "sdxl_baked_evict_priority", c.caches.sdxl_baked_evict_priority);
        c.caches.staging_ring_count = get_or<int>(*s, "staging_ring_count", c.caches.staging_ring_count);
        c.caches.staging_buffer_mib = get_or<int>(*s, "staging_buffer_mib", c.caches.staging_buffer_mib);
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
    }

    if (auto* s = find_section(ini, "defaults")) {
        c.defaults.batch_window_ms       = get_or<int>(*s, "batch_window_ms",       c.defaults.batch_window_ms);
        c.defaults.batch_max             = get_or<int>(*s, "batch_max",             c.defaults.batch_max);
        c.defaults.vae_tile_batch        = get_or<int>(*s, "vae_tile_batch",        c.defaults.vae_tile_batch);
        c.defaults.ltx_tiled_decode      = get_or<bool>(*s, "ltx_tiled_decode",  c.defaults.ltx_tiled_decode);
        // RETIRED [defaults] VRAM knobs: parsed into fields nothing read, which
        // is the silent-default failure this parser exists to prevent (main.cpp
        // states the parser rejects them). Fail loudly and name the removal.
        for (const char* dead : {"vram_safety_margin_mib", "vram_fence_floor_mib",
                                 "vram_admission_mode", "vram_admission_defer", "vram_max_defers"}) {
            if (s->find(dead) != s->end())
                throw std::runtime_error(
                    std::string("config: [defaults] ") + dead + " is RETIRED — the arena "
                    "allocator replaced the ledger/admission machinery it tuned. Remove this key.");
        }
        c.defaults.max_parallel          = parse_max_parallel(*s, "defaults");
        c.defaults.upscale_tile_batch    = get_or<int>(*s, "upscale_tile_batch",    c.defaults.upscale_tile_batch);
        c.defaults.cudnn_workspace_mib   = get_or<int>(*s, "cudnn_workspace_mib",   c.defaults.cudnn_workspace_mib);
        c.defaults.vram_prewarm     = get_or<bool>(*s, "vram_prewarm",     c.defaults.vram_prewarm);
        c.defaults.vram_prewarm_fp8 = get_or<bool>(*s, "vram_prewarm_fp8", c.defaults.vram_prewarm_fp8);
        c.defaults.vram_emptycache_min_reclaim_mib = get_or<int>(*s, "vram_emptycache_min_reclaim_mib", c.defaults.vram_emptycache_min_reclaim_mib);
        c.defaults.vram_admission_reject = get_or<bool>(*s, "vram_admission_reject", c.defaults.vram_admission_reject);
        c.defaults.vram_prefetch_reserve_mib = get_or<int>(*s, "vram_prefetch_reserve_mib", c.defaults.vram_prefetch_reserve_mib);
        c.defaults.defrag_fragmentation_threshold =
            get_or<double>(*s, "defrag_fragmentation_threshold", c.defaults.defrag_fragmentation_threshold);
        c.defaults.frag_enabled =
            get_or<bool>(*s, "frag_enabled", c.defaults.frag_enabled);
        c.defaults.frag_min_inactive_mib =
            get_or<int>(*s, "frag_min_inactive_mib", c.defaults.frag_min_inactive_mib);
        c.defaults.frag_min_teardown_interval_s =
            get_or<double>(*s, "frag_min_teardown_interval_s", c.defaults.frag_min_teardown_interval_s);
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
        // RETIRED by the card-state machine — parsed so old INIs don't error,
        // warned so nobody expects them to act, read by nothing.
        if (s->count("video_mode_dwell_ms"))
            spdlog::warn("[config] video_mode_dwell_ms is retired "
                         "(card-state machine); ignored");
        if (s->count("video_oom_reclaim_ms"))
            spdlog::warn("[config] video_oom_reclaim_ms is retired "
                         "(card-state machine); ignored");
        c.defaults.video_model_sticky_jobs = get_or<int>(*s, "video_model_sticky_jobs", c.defaults.video_model_sticky_jobs);
        c.defaults.video_model_sticky_ms   = get_or<int>(*s, "video_model_sticky_ms",   c.defaults.video_model_sticky_ms);
        c.defaults.test_fault_inject     = get_or<int>(*s, "test_fault_inject",     c.defaults.test_fault_inject);
        c.defaults.nvenc_max_sessions    = get_or<int>(*s, "nvenc_max_sessions",    c.defaults.nvenc_max_sessions);
        c.defaults.thermal_trace         = get_or<std::string>(*s, "thermal_trace", c.defaults.thermal_trace);
        c.defaults.cuda_alloc_conf       = get_or<std::string>(*s, "cuda_alloc_conf", c.defaults.cuda_alloc_conf);
        c.defaults.fb_allocator          = get_or<std::string>(*s, "fb_allocator", c.defaults.fb_allocator);
        c.defaults.fb_planner            = get_or<std::string>(*s, "fb_planner", c.defaults.fb_planner);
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
    }

    // [anima] — Cosmos DiT family tunables (all formerly env vars).
    if (auto* s = find_section(ini, "anima")) {
        c.anima.sage                   = get_or<bool>(*s, "sage",                   c.anima.sage);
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

    // [minimax_h3] — MiniMax-H3 family tunables.
    if (auto* s = find_section(ini, "minimax_h3")) {
        c.minimax_h3.text_encoder =
            get_or<std::string>(*s, "text_encoder", c.minimax_h3.text_encoder);
        c.minimax_h3.dit = get_or<std::string>(*s, "dit", c.minimax_h3.dit);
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
        c.scheduler.fusion = get_or<bool>(*s, "fusion", c.scheduler.fusion);
        c.scheduler.cpu_load_slots =
            get_or<int>(*s, "cpu_load_slots", c.scheduler.cpu_load_slots);
        c.scheduler.overprovision_slots =
            get_or<int>(*s, "overprovision_slots", c.scheduler.overprovision_slots);
        {
            auto v = get_or<std::string>(*s, "use_predicted_free_ms", "false");
            c.scheduler.use_predicted_free_ms = (v == "true" || v == "1" || v == "on" || v == "yes");
        }
        {
            auto on = [](const std::string& v) {
                return v == "true" || v == "1" || v == "on" || v == "yes";
            };
            c.scheduler.cold_claim_refuse = on(get_or<std::string>(
                *s, "cold_claim_refuse", c.scheduler.cold_claim_refuse ? "true" : "false"));
        }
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
        if (s.count("capabilities") > 0) {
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
            if (!known_capabilities().count(cap)) {
                // Built FROM known_capabilities() rather than restated. The
                // hardcoded list had drifted: it omitted five capabilities the
                // code accepts, so an operator using a valid one was told it was
                // unknown. A message that enumerates a set it does not own will
                // always drift eventually.
                std::string known;
                for (const auto& k : known_capabilities()) {
                    if (!known.empty()) known += ", ";
                    known += k;
                }
                throw std::runtime_error(
                    "[" + name + "]: deny_capabilities contains unknown capability '"
                    + cap + "'. Known: " + known);
            }
            g.deny_capabilities.insert(cap);
        }
        expand_op_gates(g);
        compute_derived_caps(g);
        // allow_models / deny_models — store raw; model groups need the
        // registry, so finalization happens later via
        // finalize_gpu_model_gates() once registry::start() has run.
        for (const auto& m : split_csv(get_or<std::string>(s, "allow_models", ""))) {
            g.allow_models.insert(m);
        }
        for (const auto& m : split_csv(get_or<std::string>(s, "deny_models", ""))) {
            g.deny_models.insert(m);
        }
        g.batch_window_ms       = get_opt_int(s, "batch_window_ms");
        g.batch_max             = get_opt_int(s, "batch_max");
        g.vae_tile_batch        = get_opt_int(s, "vae_tile_batch");
        // Per-card: may the LTX video decode TILE, or must it evict until an
        // untiled decode fits? Default (from [defaults]) is evict.
        g.ltx_tiled_decode      = get_opt_bool(s, "ltx_tiled_decode");
        g.max_parallel          = parse_max_parallel(s, name);
        g.upscale_tile_batch    = get_opt_int(s, "upscale_tile_batch");
        g.cudnn_workspace_mib   = get_opt_int(s, "cudnn_workspace_mib");
        g.prefetch_depth        = get_opt_int(s, "prefetch_depth");
        g.max_input_edge        = get_opt_int(s, "max_input_edge");
        g.max_output_edge       = get_opt_int(s, "max_output_edge");
        g.overprovision_resident = get_opt_int(s, "overprovision_resident");
        g.overprovision_cold    = get_opt_int(s, "overprovision_cold");
        g.parallel_stages       = std::max(1, get_or<int>(s, "parallel_stages", 1));
        c.gpus.push_back(std::move(g));
    }

    return c;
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
