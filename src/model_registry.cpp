#include "foxburrow/ascii_case.hpp"
#include "foxburrow/model_registry.hpp"
#include "foxburrow/prompt_embeddings.hpp"
#include "foxburrow/moss_pipeline.hpp"

#include "foxburrow/checksum.hpp"
#include "foxburrow/content_digest.hpp"
#include "foxburrow/lora_keys.hpp"
#include "foxburrow/model_file_unreadable.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/safetensors_metadata.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/inotify.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <map>
#include <utility>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <set>

namespace foxburrow {
namespace {
// Erase an index row only if it still points at THIS entry: two files can
// share a lowered name or a hash (copy, rename mid-scan), and a blind erase
// un-indexed a different, still-live model.
template <class Index>
void erase_index_if(Index& index, const std::string& key,
                    const std::shared_ptr<ModelEntry>& e) {
    if (auto jt = index.find(key); jt != index.end() && jt->second == e) index.erase(jt);
}
}  // namespace

bool valid_namespace(std::string_view ns) {
    return !ns.empty() && ns.size() <= 32 && std::all_of(ns.begin(), ns.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    });
}

std::string index_key(std::string_view ns, std::string_view key) {
    if (ns.empty()) return std::string(key);
    std::string out;
    out.reserve(ns.size() + 1 + key.size());
    out.append(ns).push_back('/');
    out.append(key);
    return out;
}

std::filesystem::path namespace_dir(const std::filesystem::path& dir, std::string_view ns) {
    return ns.empty() ? dir : dir / kNamespaceDirName / std::string(ns);
}

std::filesystem::path private_lora_dir_of(const std::filesystem::path& lora_dir, std::string_view ns) {
    return namespace_dir(lora_dir, ns) / ModelRegistry::kPrivateLoraDirName;
}

namespace {

// An entry's keys in the name and hash indexes (index_key: of its namespace).
std::string name_key(const ModelEntry& e) { return index_key(e.ns, ascii_lower(e.name)); }
std::string hash_key(const ModelEntry& e, const std::string& hash) { return index_key(e.ns, hash); }

// ---- hashing-progress formatting helpers ----------------------------------

// Group an integer with thousands separators: 12345 -> "12,345".
std::string commafy(std::uint64_t v) {
    std::string s = std::to_string(v);
    std::string out;
    out.reserve(s.size() + s.size() / 3);
    const int n = static_cast<int>(s.size());
    for (int i = 0; i < n; ++i) {
        if (i && (n - i) % 3 == 0) out.push_back(',');
        out.push_back(s[i]);
    }
    return out;
}

// Humanize a duration in seconds: "2d 4h", "3h 12m", "5m 09s", "42s".
std::string human_dur(double sec) {
    if (!std::isfinite(sec) || sec < 0) return "—";
    auto s = static_cast<std::uint64_t>(sec + 0.5);
    const std::uint64_t d = s / 86400; s %= 86400;
    const std::uint64_t h = s / 3600;  s %= 3600;
    const std::uint64_t m = s / 60;    s %= 60;
    char buf[48];
    if      (d) std::snprintf(buf, sizeof buf, "%llud %lluh", (unsigned long long)d, (unsigned long long)h);
    else if (h) std::snprintf(buf, sizeof buf, "%lluh %llum", (unsigned long long)h, (unsigned long long)m);
    else if (m) std::snprintf(buf, sizeof buf, "%llum %02llus", (unsigned long long)m, (unsigned long long)s);
    else        std::snprintf(buf, sizeof buf, "%llus", (unsigned long long)s);
    return buf;
}

// Files-per-minute, with a decimal only when the rate is slow enough to need it.
std::string fmt_rate(double per_min) {
    char buf[32];
    if (per_min >= 100.0) std::snprintf(buf, sizeof buf, "%.0f/min", per_min);
    else                  std::snprintf(buf, sizeof buf, "%.1f/min", per_min);
    return buf;
}

// Compact unicode progress bar: ▕████████░░░░░░░░░░░░▏
std::string progress_bar(double frac, int width = 18) {
    frac = frac < 0 ? 0 : (frac > 1 ? 1 : frac);
    const int fill = static_cast<int>(frac * width + 0.5);
    std::string b = "▕";  // ▕
    for (int i = 0; i < width; ++i) b += (i < fill ? "█" : "░");  // █ / ░
    b += "▏";  // ▏
    return b;
}

// Above this many pending files we consider the run a "bulk" batch: per-file
// log lines drop to debug and the periodic progress line takes over.
constexpr std::uint64_t kBulkThreshold = 8;
// Minimum gap between progress lines.
constexpr double kProgressIntervalS = 3.0;

std::int64_t file_mtime_ns(const std::filesystem::path& p) {
    std::error_code ec;
    auto ftime = std::filesystem::last_write_time(p, ec);
    if (ec) return 0;
    // Convert file_clock to system epoch ns; portable-ish via duration_cast.
    auto sys = std::chrono::file_clock::to_sys(ftime);
    return std::chrono::duration_cast<std::chrono::nanoseconds>(sys.time_since_epoch()).count();
}

// Read the JSON header of a safetensors file without mapping the data section.
// Returns parsed JSON; empty object on failure.
// `unread` (when asked for) says the empty answer is of the READING (the file would not open, changed
// under the read, or the read failed), not of the file's bytes.
nlohmann::json read_safetensors_header(const std::filesystem::path& path,
                                      std::uint64_t& header_span,
                                      const FileVersion& expected,
                                      bool* unread = nullptr) {
    header_span = 0;
    if (unread) *unread = true;
    UniqueFile file(std::fopen(path.c_str(), "rb"));
    try {
        if (!file || FileVersion::read_descriptor(::fileno(file.get())) != expected)
            return nlohmann::json::object();
        auto metadata = read_safetensors_metadata(
            static_cast<std::uint64_t>(expected.size),
            [&file](void* dst, std::size_t bytes, std::uint64_t offset) {
                if (::fseeko(file.get(), static_cast<off_t>(offset), SEEK_SET) != 0 ||
                    std::fread(dst, 1, bytes, file.get()) != bytes)
                    throw std::runtime_error("short safetensors metadata read");
            });
        if (FileVersion::read_descriptor(::fileno(file.get())) != expected)
            return nlohmann::json::object();
        header_span = 8 + metadata.bytes;
        if (unread) *unread = false;
        return std::move(metadata.header);
    } catch (const std::runtime_error&) {
        // (the reader's own words about the bytes, unless the stream itself failed or the file
        // changed under the read)
        if (unread) *unread = std::ferror(file.get()) != 0 ||
                              FileVersion::read_descriptor(::fileno(file.get())) != expected;
        return nlohmann::json::object();
    } catch (const nlohmann::json::exception&) {
        if (unread) *unread = false;
        return nlohmann::json::object();
    } catch (const std::exception&) {
        return nlohmann::json::object();
    }
}

// Pull the first integer in a "[a,b,c]" JSON shape list. Helper for cheap
// shape probes on the safetensors header without materializing anything.
int shape_at(const nlohmann::json& entry, std::size_t idx) {
    if (!entry.is_object() || !entry.contains("shape")) return -1;
    const auto& s = entry["shape"];
    if (!s.is_array() || idx >= s.size()) return -1;
    // audit (HIGH crash): a non-integer shape element (corrupt/adversarial header) would throw
    // nlohmann::json::type_error out of .get<int>(), up through classify/process_entry/hasher_loop
    // (a raw std::thread entry point) -> std::terminate. One bad dropped-in .safetensors must not
    // crash the daemon, so guard the element type too.
    if (!s[idx].is_number_integer()) return -1;
    // audit (hostile-file misclassify): a safetensors header dim is int64. Reading
    // it straight into `int` truncates the high bits, so a crafted out-of-range dim
    // (e.g. 2^32 + 128) would wrap to a small value and spoof a shape probe
    // (== 128, == 2048, ...). Read the full int64 and reject anything outside int
    // range so it can never match a probe constant. Valid models (normal dims) are
    // far below INT_MAX and are unchanged.
    const std::int64_t v = s[idx].get<std::int64_t>();
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max())
        return -1;
    return static_cast<int>(v);
}

// Classifier version. BUMP THIS whenever classify() below changes in a way that could alter an
// already-cached entry's kind or lora_arch. On the next scan, cached entries whose stored "cv"
// differs are RE-CLASSIFIED from the header only (a ~1 MB read) -- the cached full-file hash is
// kept, so there is no expensive re-hash and no need to clear the fpcache. History:
//   "1"  SDXL mixed-context fix + Anima kohya/PEFT LoRA detection.
//   "2"  Anima diffusion_model.blocks. detection also accepts .lora_down/.lora_up (not just .lora_A/B).
//   "3"  Wan 2.2 DiT / VAE / umT5 + Wan LoRA detection. The Wan VAE and the Anima (Wan 2.1) VAE
//        BOTH have a bare top-level conv2.weight, so an already-cached Wan VAE was stamped
//        AnimaVAE; and a Wan LoRA matched the Anima diffusion_model.blocks. branch and was
//        stamped arch=anima. Both need a re-classify.
//   "5"  LTX text-encoder detection no longer keys on spiece_model alone -- umT5-XXL has one too and
//        the LTX branch runs first, so umT5 was stamped LtxTextEncoder and Wan lost its encoder.
//   "4"  LTX-2.3 DiT / text projection / Gemma text encoder / TAE detection. The LTX branch was
//        added to classify() WITHOUT bumping this, so every LTX file that had already been scanned
//        kept its pre-LTX kind (Unknown) forever: the daemon advertised no ltx_checkpoints, the bot
//        found none, PickWanModel() fell back to a Wan DiT, and every /video silently ran WAN. The
//        LTX pipeline was never reached at all.
// H3 detection (DiT/TE/VAE kinds and the LoRA arch) was added WITHOUT bumping
// this, deliberately. A bump invalidates every cached classification in the
// fleet and forces a full re-scan on the next start of every burrow -- and on a
// production box that is thousands of LoRAs re-read at once, for a family none
// of them had ever classified before. H3 is brand new: nothing in any existing
// fpcache was ever stamped with an H3 kind, so there is no stale entry to
// correct. The one box that had already scanned H3 files had its H3 cache
// entries removed by hand instead.
//   "6"  ComfyUI-native SD-family LoRAs (diffusion_model.input_blocks.* /
//        text_encoders.clip_{l,g}.* with lora_down/lora_up/diff/diff_b) are
//        normalised to kohya keys and classified as LoRAs. Every one already
//        scanned was cached as "unknown" and never advertised; six on maltose.
//        The bump costs one header re-read per cached file on the next start.
//   "7"  SD-family LoRAs keyed the diffusers / PEFT way (unet.down_blocks.*,
//        text_encoder.* / text_encoder_2.*, the attention-processor form),
//        SimpleTuner's lycoris_* and kohya's oft_unet_* are normalised to
//        kohya keys and classified as LoRAs. Each was cached as "unknown".
//   "8"  A diffusers "transformer.*" LoRA whose only SD-looking keys are its
//        "text_encoder.*" ones stays unknown ("7" called it an SDXL LoRA).
//   "9"  An H3 LoRA in kohya's spelling (lora_unet_blocks_N_attn_qkv_proj...)
//        is an H3 LoRA: it was stamped arch=anima and refused on every H3 job.
//   "10" MOSS checkpoints and LoRAs. A pre-MOSS daemon filed them as Unknown,
//        as Z-Image LoRAs, or (kohya / ComfyUI spellings) as SDXL. The reuse
//        rule below re-reads Unknown rows, Z-Image LoRA rows, MossDiT rows and
//        any file in a configured [dirs] moss or a directory named "moss"
//        (any case) at or below the scan root; SDXL rows elsewhere keep
//        their cached kind (a kohya MOSS LoRA outside a moss directory is a
//        known gap).
//   "11" An H3 LoRA saved by PEFT with its adapter name in the key
//        (blocks.N.attn.out_proj.lora_A.default.weight) is an H3 LoRA; "10"
//        filed it as Unknown although the H3 loader reads that spelling
//        (LoRA #40101). "11" re-reads Unknown rows only.
//   "12", "13": kClassifierRevision (model_registry.hpp), which this number now is:
//        a LoRA is the architecture a test finds in it, and there is no default.
// A LoRA's architecture as the classification cache holds it: the family's
// word, and the empty string for one that is unset (as it always was).
std::string arch_to_cache(const std::optional<ModelFamily>& arch) {
    return arch ? std::string(family_to_string(*arch)) : std::string();
}

std::optional<ModelFamily> arch_from_cache(std::string_view word) {
    if (word.empty()) return std::nullopt;
    const ModelFamily family = family_from_string(word);
    return family == ModelFamily::Unknown ? std::nullopt : std::optional<ModelFamily>{family};
}
static constexpr std::pair<ModelKind, std::string_view> kKindTokens[] = {
    {ModelKind::Unknown, "unknown"}, {ModelKind::SDXLCheckpoint, "sdxl"},
    {ModelKind::SD15Checkpoint, "sd15"}, {ModelKind::LoRA, "lora"},
    {ModelKind::ZImageDiT, "zi_dit"}, {ModelKind::ZImageVAE, "zi_vae"},
    {ModelKind::ZImageTextEncoder, "zi_te"}, {ModelKind::Flux2DiT, "f2_dit"},
    {ModelKind::Flux2VAE, "f2_vae"}, {ModelKind::Flux2TextEncoder, "f2_te"},
    {ModelKind::AnimaDiT, "an_dit"}, {ModelKind::AnimaVAE, "an_vae"},
    {ModelKind::AnimaTextEncoder, "an_te"}, {ModelKind::LtxDiT, "lt_dit"},
    {ModelKind::LtxTAE, "lt_tae"}, {ModelKind::LtxTextEncoder, "lt_te"},
    {ModelKind::LtxTextProjection, "lt_proj"}, {ModelKind::H3DiT, "h3_dit"},
    {ModelKind::H3TextEncoder, "h3_te"}, {ModelKind::H3VideoVAE, "h3_vvae"},
    {ModelKind::H3AudioVAE, "h3_avae"}, {ModelKind::MossDiT, "ms_dit"},
    {ModelKind::MossTextEncoder, "ms_te"}, {ModelKind::Upscaler, "upscaler"},
    {ModelKind::Tagger, "tagger"}, {ModelKind::BgRemover, "bgremover"},
    {ModelKind::VisionEmbedder, "embed_vision"}, {ModelKind::TextEmbedder, "embed_text"},
    {ModelKind::StandaloneVAE, "vae"}, {ModelKind::Embedding, "embedding"},
    {ModelKind::NamedFile, "file"}
};

std::optional<ModelKind> cached_kind(std::string_view token) {
    for (const auto& [kind, name] : kKindTokens)
        if (name == token) return kind;
    return std::nullopt;
}

// A file version's stamp (FileVersion::token: device, inode, size, mtime, ctime) without its device, which
// is what a cached row is compared by. The device says nothing about the file: a dataset mounted again is
// given another st_dev (every ZFS dataset after a reboot -- maltose's LoRA library went from 77 to 78 on
// 2026-10-16 and re-hashed all of it). Rows still store the whole token, so the file format is unchanged.
// Accepted with it (owner, 2026-10-16: same size and date is the same file): on a filesystem with whole-
// second times, another one mounted on the same folder could show a different file at the same name with
// every remaining field equal, and its cached digest would be reused.
std::string_view stamp_without_device(std::string_view token) {
    const auto colon = token.find(':');
    return colon == std::string_view::npos ? token : token.substr(colon + 1);
}

// A unit's sidecars in its cache row (`sc`): "<file name>|<version stamp, no device>|<sha256>" joined by
// ';'. Read back as file name -> (stamp, sha256).
std::string sidecars_to_cache(const std::vector<Sidecar>& sidecars) {
    std::string out;
    for (const auto& sidecar : sidecars) {
        if (!sidecar.version || sidecar.sha256.empty()) continue;
        if (!out.empty()) out.push_back(';');
        out += sidecar.path.filename().string();
        out.push_back('|');
        out += stamp_without_device(sidecar.version->token());
        out.push_back('|');
        out += sidecar.sha256;
    }
    return out;
}

std::map<std::string, std::pair<std::string, std::string>> sidecars_from_cache(std::string_view text) {
    std::map<std::string, std::pair<std::string, std::string>> out;
    while (!text.empty()) {
        const auto end = text.find(';');
        const auto one = text.substr(0, end);
        const auto a = one.find('|');
        const auto b = a == std::string_view::npos ? a : one.find('|', a + 1);
        if (b != std::string_view::npos)
            out.emplace(std::string(one.substr(0, a)),
                        std::pair{std::string(one.substr(a + 1, b - a - 1)), std::string(one.substr(b + 1))});
        if (end == std::string_view::npos) break;
        text.remove_prefix(end + 1);
    }
    return out;
}

// Whether a registered side unit is no longer the files on disk: its weight file's version, or the set
// or version of its sidecars. (Asked of side units only: the watcher sees every other kind change.)
bool unit_changed(const ModelEntry& known, const std::vector<Sidecar>& now) {
    if (FileVersion::read(known.path) != known.file_version) return true;
    if (known.sidecars.size() != now.size()) return true;
    for (std::size_t i = 0; i < now.size(); ++i)
        if (known.sidecars[i].path != now[i].path ||
            FileVersion::read(now[i].path) != known.sidecars[i].version)
            return true;
    return false;
}

// (a directory named "moss", any case)
bool is_moss_dir_name(const std::filesystem::path& part) {
    return ascii_iequals(part.string(), "moss");
}

FpRow fingerprint_row(const ModelEntry& e) {
    FpRow row;
    row.file = e.path.filename().string();
    row.size = e.size_bytes;
    row.mtime_ns = e.mtime_ns;
    row.sha256 = e.sha256;
    // (`cv` is the revision the entry's classification was MADE under, which is
    // not this build's for an entry still waiting to be read again: a row
    // written for it, by a rename or a move, must stay one that is read again)
    row.extras = {{"v", "3"}, {"cv", std::to_string(e.classification_revision)},
                  {"sha256_data", e.sha256_data}, {"v_pred", e.sdxl_v_pred ? "1" : "0"},
                  {"ztsnr", e.sdxl_ztsnr ? "1" : "0"}, {"lora_arch", arch_to_cache(e.lora_arch)}};
    for (const auto& [kind, name] : kKindTokens)
        if (kind == e.kind) { row.extras["kind"] = std::string(name); break; }
    if (e.kind == ModelKind::MossDiT) row.extras["moss_steps"] = std::to_string(e.moss_steps);
    if (e.file_version) row.extras["file_version"] = e.file_version->token();
    if (e.last_use_day) row.extras["lu"] = std::to_string(e.last_use_day);
    if (!e.sidecars.empty()) row.extras["sc"] = sidecars_to_cache(e.sidecars);
    return row;
}

// The row that takes over from `previous` for the same bytes: on a v2 migration, under a new name or in a
// new folder. fingerprint_row holds only the registry's fields;
// this also carries an Unknown's reason and what others stored against the content (the dispatcher's
// payload digests), both only while the sha256 is the one `previous` was written for.
FpRow superseding_row(const ModelEntry& e, const std::optional<FpRow>& previous) {
    FpRow row = fingerprint_row(e);
    if (!previous || row.sha256.empty() || previous->sha256 != row.sha256) return row;
    for (const auto& [key, value] : previous->extras) {
        const bool reason = key == "why" && e.kind == ModelKind::Unknown;
        if (reason || key.starts_with(ModelRegistry::kContentExtraPrefix))
            row.extras.emplace(key, value);
    }
    return row;
}

// ── What a LoRA file is ─────────────────────────────────────────────────────
//
// THE rule: a family is told by its modules' NAMES and their WIDTH (the input
// width of a module's down factor). Names alone are what failed before: a Flux
// LoRA in the diffusers spelling was read as LTX, a Wan one in kohya's as
// Anima, a HunyuanDiT one as H3. Every key is read through lora_canon_module
// (lora_keys.hpp), the function the loaders find a module by, so a spelling a
// loader reads is a spelling this knows.
//
// LoraFacts is what one pass over the header's keys keeps of a LoRA: per ROOT
// (the name in front of a block's number: "transformerblocks", "doubleblocks",
// "blocks", "layers", a UNet's "inputblocks" ...), the highest block number and
// each module name after the number with its width. lora_family() is the table
// of tests over it.
struct LoraFacts {
    struct Root {
        int max_index = -1;
        std::map<std::string, int, std::less<>> modules;   // name after the block number -> width (-1: none read)
    };
    std::map<std::string, Root, std::less<>> roots;
    bool has_factor = false;       // a low-rank / LyCORIS / diff factor: the file IS an adapter
    // SD UNet families
    bool unet = false;             // an SD UNet's own blocks
    int  unet_context = -1;        // widest cross-attention context (attn2.to_k): 2048 SDXL, 1024 SD 2, 768 SD 1
    int  unet_depth = -1;          // highest transformer_blocks index inside a UNet attention: > 0 only in SDXL
    bool te_second = false;        // a second text encoder (CLIP-G): SDXL only
    bool te_single = false;        // the one text encoder of SD 1 / SD 2 ("lora_te_")
    int  te_width = -1;            // that encoder's width: 768 SD 1, 1024 SD 2
    bool sd_text_encoder = false;  // a CLIP text encoder of an SD family, under any prefix
    bool anima_te = false;         // Anima's Qwen3 text encoder ("lora_te_layers_")
    bool kohya_flat_blocks = false;   // "lora_unet_blocks_<digit>": a flat DiT stack in kohya's spelling

    void note(std::string_view key, const nlohmann::json& entry) {
        const std::string_view suffix = lora_adapter_suffix(key);
        if (suffix.empty()) return;
        // (a scale or a norm beside a factor is not one: an activation's
        // ".alpha" in a checkpoint must not make the file an adapter)
        static constexpr std::string_view kNotFactors[] = {
            ".alpha", ".scalar", ".rescale", ".on_input", ".dora_scale", ".w_norm", ".b_norm",
            ".lora_magnitude_vector", ".lora_magnitude_vector.weight"};
        if (std::find(std::begin(kNotFactors), std::end(kNotFactors), suffix) == std::end(kNotFactors))
            has_factor = true;
        // A module's width is the input width of its DOWN factor: the three
        // spellings every loader reads (kLoraDownSuffixes), and the ones only
        // an SD file is written with.
        static constexpr std::string_view kOtherDownFactors[] = {
            ".lora.down.weight", "_lora.down.weight", ".lora_linear_layer.down.weight", ".hada_w1_b", ".hada_w2_b"};
        const bool down = std::find(std::begin(kLoraDownSuffixes), std::end(kLoraDownSuffixes), suffix) != std::end(kLoraDownSuffixes) ||
            std::find(std::begin(kOtherDownFactors), std::end(kOtherDownFactors), suffix) != std::end(kOtherDownFactors);
        const int width = down ? shape_at(entry, 1) : -1;
        std::string stem(key.substr(0, key.size() - suffix.size()));
        // (diffusers' older attention-processor files: "...attn2.processor.to_k")
        if (const auto at = stem.find(".processor"); at != std::string::npos) stem.erase(at, 10);

        // Text encoders: not a block of the denoiser, and told by their prefix.
        const auto starts = [&](std::string_view prefix) { return std::string_view(stem).substr(0, prefix.size()) == prefix; };
        if (starts("lora_te_layers_")) { anima_te = true; return; }
        const bool second = starts("lora_te2_") || starts("text_encoder_2.") || starts("text_encoders.clip_g.");
        const bool single = starts("lora_te_") || starts("text_encoder.");
        if (second || single || starts("lora_te") || starts("text_encoders.") || starts("lora_prior_te")) {
            te_second = te_second || second;
            te_single = te_single || single;
            sd_text_encoder = sd_text_encoder || stem.find("text_model") != std::string::npos;
            // (the encoder's own width: a projection's or the first MLP layer's
            // input. The second MLP layer's is four times it, and says nothing.)
            const auto ends = [&](std::string_view tail) {
                return stem.size() >= tail.size() && stem.compare(stem.size() - tail.size(), tail.size(), tail) == 0; };
            if (single && width > te_width && stem.find("text_model") != std::string::npos &&
                (ends("q_proj") || ends("k_proj") || ends("v_proj") || ends("mlp_fc1") || ends("mlp.fc1")))
                te_width = width;
            return;
        }
        if (starts("lora_unet_blocks_") && stem.size() > 17 && stem[17] >= '0' && stem[17] <= '9')
            kohya_flat_blocks = true;

        const std::string canon = lora_canon_module(stem);
        std::size_t a = 0;
        while (a < canon.size() && (canon[a] < '0' || canon[a] > '9')) ++a;
        std::size_t b = a;
        while (b < canon.size() && canon[b] >= '0' && canon[b] <= '9') ++b;
        Root& root = roots[canon.substr(0, a)];
        if (b > a && b - a < 6) root.max_index = std::max(root.max_index, std::stoi(canon.substr(a, b - a)));
        const std::string module = canon.substr(b);
        auto [slot, added] = root.modules.try_emplace(module, width);
        if (!added && width > slot->second) slot->second = width;

        // (a root BEGINS with one of these: diffusers' middle is
        // "mid_block.attentions.0...", whose letters run on past "midblock")
        static constexpr std::string_view kUnetRoots[] = {
            "inputblocks", "outputblocks", "middleblock", "downblocks", "upblocks", "midblock"};
        const std::string_view root_name = std::string_view(canon).substr(0, a);
        if (std::any_of(std::begin(kUnetRoots), std::end(kUnetRoots),
                        [&](std::string_view unet) { return root_name.substr(0, unet.size()) == unet; })) {
            unet = true;
            // (looked for in the whole name: the mid block's attention and depth
            // are in the root's letters)
            if (canon.size() >= 8 && canon.compare(canon.size() - 8, 8, "attn2tok") == 0 && width > unet_context)
                unet_context = width;
            if (const auto at = canon.find("transformerblocks"); at != std::string::npos) {
                std::size_t d = at + 17, e = d;
                while (e < canon.size() && canon[e] >= '0' && canon[e] <= '9') ++e;
                if (e > d && e - d < 4) unet_depth = std::max(unet_depth, std::stoi(canon.substr(d, e - d)));
            }
        }
    }

    const Root* root(std::string_view name) const {
        const auto it = roots.find(name);
        return it == roots.end() ? nullptr : &it->second;
    }
    // Whether a root has a module of one of these names.
    static bool has(const Root* r, std::initializer_list<std::string_view> names) {
        if (!r) return false;
        for (const auto name : names) if (r->modules.find(name) != r->modules.end()) return true;
        return false;
    }
    // Whether a root has a module whose name begins with one of these.
    static bool has_prefix(const Root* r, std::initializer_list<std::string_view> prefixes) {
        if (!r) return false;
        for (const auto& [name, width] : r->modules)
            for (const auto prefix : prefixes)
                if (std::string_view(name).substr(0, prefix.size()) == prefix) return true;
        return false;
    }
    // Whether one of these modules of a root has this width.
    static bool wide(const Root* r, std::initializer_list<std::string_view> names, int width) {
        if (!r) return false;
        for (const auto name : names)
            if (const auto it = r->modules.find(name); it != r->modules.end() && it->second == width) return true;
        return false;
    }
    // Whether any of these modules of a root has a width that was read.
    static bool measured(const Root* r, std::initializer_list<std::string_view> names) {
        if (!r) return false;
        for (const auto name : names)
            if (const auto it = r->modules.find(name); it != r->modules.end() && it->second > 0) return true;
        return false;
    }
    static int top(const Root* r) { return r ? r->max_index : -1; }

    // Whether the file is an adapter of an SD family (a UNet's blocks, or an SD
    // text encoder), whichever of them it is.
    bool sd_family() const { return unet || sd_text_encoder || te_second || te_single; }
};

// THE table of tests: the architecture of a LoRA, or none when no test knows
// the file. Never a default. In this order; the first that holds wins. (The
// table as prose, and its known gaps: docs/LORA_CLASSIFIER.md.)
std::optional<ModelFamily> lora_family(const LoraFacts& f) {
    using L = LoraFacts;
    // ---- an SD UNet: SDXL, SD 1.x or SD 2.x by what only one of them has ----
    if (f.unet) {
        if (f.te_second)             return ModelFamily::SDXL;   // a second text encoder
        if (f.unet_context == 2048)  return ModelFamily::SDXL;
        if (f.unet_depth >= 1)       return ModelFamily::SDXL;   // SD 1 / SD 2 attentions are one block deep
        if (f.unet_context == 768)   return ModelFamily::SD15;
        if (f.unet_context == 1024)  return ModelFamily::SD2;
        if (f.te_single && f.te_width == 1024) return ModelFamily::SD2;
        if (f.te_single && f.te_width == 768)  return ModelFamily::SD15;
        return std::nullopt;
    }

    const L::Root* layers = f.root("layers");
    const L::Root* context_refiner = f.root("contextrefiner");
    const L::Root* noise_refiner = f.root("noiserefiner");
    // ---- MOSS-Image: layers.N.proj.* ----
    // (a width where one can be read: 3072 MOSS, 3840 Z-Image, 2304 Lumina 2)
    const std::initializer_list<std::string_view> moss = {"projq", "projk", "projv", "projo", "projqkv", "projffnupgate"};
    if (L::has(layers, moss) || L::has(layers, {"projffndown"})) {
        if (!L::measured(layers, moss) || L::wide(layers, moss, 3072)) return ModelFamily::Moss;
        return std::nullopt;
    }
    // ---- Z-Image (diffusers' to_q / to_k / to_v, or the model's own fused qkv) and Lumina 2 ----
    for (const L::Root* r : {layers, context_refiner, noise_refiner}) {
        const std::initializer_list<std::string_view> zimage = {
            "attentiontoq", "attentiontok", "attentiontov", "attentiontoout0", "attentionqkv", "attentionout", "feedforwardw1"};
        if (L::has(r, zimage) || L::has(r, {"feedforwardw2", "feedforwardw3", "adalnmodulation0"})) {
            if (!L::measured(r, zimage) || L::wide(r, zimage, 3840)) return ModelFamily::ZImage;
            return std::nullopt;
        }
        const std::initializer_list<std::string_view> lumina = {"attntoq", "attntok", "attntov", "attntoout0", "feedforwardlinear1"};
        if (L::has(r, lumina) || L::has(r, {"feedforwardlinear2", "feedforwardlinear3"})) {
            if (!L::measured(r, lumina) || L::wide(r, lumina, 2304)) return ModelFamily::Lumina2;
            return std::nullopt;
        }
    }
    if (f.root("doublestreamblocks") || f.root("singlestreamblocks")) return ModelFamily::HiDream;
    if (f.root("doublelayers") || f.root("singlelayers") || f.root("jointlayers")) return ModelFamily::AuraFlow;

    // ---- Flux-shaped, in the model's own names: Flux.1 (and Chroma), Flux.2, Hunyuan Video ----
    const L::Root* dbl = f.root("doubleblocks");
    const L::Root* sgl = f.root("singleblocks");
    if (dbl || sgl) {
        if (L::has(dbl, {"imgmlpfc1", "imgmlpfc2", "txtmlpfc1", "txtmlpfc2", "imgmodlinear", "txtmodlinear"}) ||
            L::has(sgl, {"modulationlinear"}))
            return ModelFamily::HunyuanVideo;
        const std::initializer_list<std::string_view> attn = {"imgattnqkv", "imgattnproj", "txtattnqkv", "txtattnproj"};
        const std::initializer_list<std::string_view> mlp = {"imgmlp2", "txtmlp2"};
        const bool flux2 =
            L::wide(dbl, attn, 4096) || L::wide(dbl, attn, 6144) ||
            L::wide(sgl, {"linear1"}, 4096) || L::wide(sgl, {"linear1"}, 6144) ||
            L::wide(dbl, mlp, 9216) || L::wide(dbl, mlp, 18432) ||
            L::wide(sgl, {"linear2"}, 12288) || L::wide(sgl, {"linear2"}, 16384) || L::wide(sgl, {"linear2"}, 24576);
        if (flux2) return ModelFamily::Flux2;
        // By the counts, where no width was measured (a LoKr has none to measure):
        // more than forty single blocks is Flux.2 Dev's 48 alone; Hunyuan Video
        // has 20 + 40, Flux.1 19 + 38.
        if (L::top(sgl) >= 40) return ModelFamily::Flux2;
        if (L::top(dbl) >= 19 || L::top(sgl) >= 38) return ModelFamily::HunyuanVideo;
        if (L::wide(dbl, attn, 3072) || L::wide(sgl, {"linear1"}, 3072) ||
            L::wide(dbl, mlp, 12288) || L::wide(sgl, {"linear2"}, 15360))
            return ModelFamily::Flux1;
        return std::nullopt;
    }

    // ---- diffusers' joint-attention transformers: Flux.1, Flux.2, SD 3, Qwen, AuraFlow ----
    const L::Root* tb = f.root("transformerblocks");
    const L::Root* stb = f.root("singletransformerblocks");
    const std::initializer_list<std::string_view> joint = {
        "attntoq", "attntok", "attntov", "attntoout0", "attnaddkproj", "attnaddqproj", "attnaddvproj", "attntoqkvmlpproj"};
    if (stb || L::has(tb, joint) ||
        L::has_prefix(tb, {"imgmlp", "txtmlp", "imgmod", "txtmod", "ffcontext", "fflinearin", "fflinearout", "norm1linear"})) {
        const auto w = [&](int width) { return L::wide(tb, joint, width) || L::wide(stb, joint, width); };
        if (L::has(stb, {"attntoqkvmlpproj"}) || L::has_prefix(tb, {"fflinearin", "fflinearout", "ffcontextlinear"}) ||
            w(4096) || w(6144))
            return ModelFamily::Flux2;
        if (w(1536) || w(2432)) return ModelFamily::SD3;
        if (L::has_prefix(tb, {"imgmlp", "txtmlp", "imgmod", "txtmod"}) || (L::top(tb) >= 20 && !stb))
            return ModelFamily::Qwen;                                      // 60 blocks, no single stream
        // Hunyuan Video in diffusers' spelling has these same names at Flux.1's
        // width, and is told by its counts alone, as in its native spelling
        // above: 20 + 40 blocks against Flux.1's 19 + 38.
        // (and more than forty single blocks is Flux.2 Dev's 48, as above)
        if (stb && L::top(stb) >= 40) return ModelFamily::Flux2;
        if (stb && (L::top(tb) >= 19 || L::top(stb) >= 38)) return ModelFamily::HunyuanVideo;
        // (joint blocks 0..19 and no single stream: Hunyuan Video's twenty or the
        // first third of Qwen's sixty, and nothing tells)
        if (!stb && L::top(tb) == 19) return std::nullopt;
        if (stb && L::has(stb, {"attntoout0"}) && L::top(stb) <= 31 && L::top(tb) <= 3)
            return ModelFamily::AuraFlow;                                  // 4 joint + 32 single
        if (stb || L::has_prefix(tb, {"ffnet", "ffcontextnet", "norm1linear"})) return ModelFamily::Flux1;
        return std::nullopt;   // joint blocks only, 3072 wide: Flux.1 or Qwen, and nothing tells
    }

    // ---- transformer_blocks with numbered attentions: LTX, Mochi, PixArt ----
    if (L::has_prefix(tb, {"attn1", "attn2", "audioattn", "audiotovideoattn", "videotoaudioattn", "ffnet", "audioff",
                           "patchifyproj", "projout"})) {
        const std::initializer_list<std::string_view> self = {"attn1toq", "attn1tok", "attn1tov", "attn1toout0"};
        if (L::wide(tb, self, 4096) || L::wide(tb, self, 2048)) return ModelFamily::LTX;   // 2048: LTX-Video 0.9
        // (3072 is CogVideoX-5B's width too, with 42 blocks to Mochi's 48; 1152
        // is other 28-block-or-deeper DiTs' too: the block count must not exceed the family's)
        if (L::wide(tb, self, 3072)) return L::top(tb) >= 42 && L::top(tb) <= 47 ? std::optional{ModelFamily::Mochi} : std::nullopt;
        if (L::wide(tb, self, 1152)) return L::top(tb) <= 27 ? std::optional{ModelFamily::PixArt} : std::nullopt;
        if (!L::measured(tb, self)) return ModelFamily::LTX;   // no self-attention width to read: the names decide, as they did
        return std::nullopt;
    }

    // ---- a flat stack of blocks: HunyuanDiT, H3, Wan, Anima ----
    const L::Root* blocks = f.root("blocks");
    const L::Root* refiner = f.root("tokenrefinerblocks");
    if (L::has(blocks, {"attn1wqkv", "attn1qproj", "attn1outproj", "attn2qproj", "attn2kvproj", "attn2outproj"}))
        return ModelFamily::HunyuanDiT;
    const std::initializer_list<std::string_view> h3 = {"attnqkvproj", "attnoutproj", "mlpfc1", "mlpfc2", "adalnprojlinear"};
    if (L::has(blocks, h3) || L::has(refiner, h3) || f.root("finallayeradalnprojlinear")) {
        const std::initializer_list<std::string_view> measure = {"attnqkvproj", "mlpfc1"};
        if (L::wide(blocks, measure, 5376) || L::wide(refiner, measure, 5376)) return ModelFamily::MinimaxH3;
        if (!L::measured(blocks, measure) && !L::measured(refiner, measure)) return ModelFamily::MinimaxH3;
        return std::nullopt;   // H3's names at another model's width
    }
    if (L::has(blocks, {"selfattnq", "selfattnk", "selfattnv", "selfattno", "crossattnq", "crossattnk", "crossattnv",
                        "crossattno", "crossattnkimg", "crossattnvimg", "ffn0", "ffn2",
                        "attn1toq", "attn1tok", "attn1tov", "attn1toout0", "attn2toq", "attn2tok", "attn2tov",
                        "attn2toout0", "attn2addkproj", "attn2addvproj", "ffnnet0proj", "ffnnet2"}))
        return ModelFamily::Wan;
    // Anima (Cosmos-Predict2). By its module names, and, for kohya's
    // "lora_unet_blocks_<digit>", by the flat stack alone: a LoRA that trained
    // only the MLP, or only some projections, has none of the names a
    // fingerprint would ask for (it is every flat-stack family above that is
    // excluded first, not Anima that is narrowed).
    if (L::has_prefix(blocks, {"selfattn", "crossattn", "mlplayer", "adalnmodulation"}) || f.kohya_flat_blocks ||
        f.anima_te)
        return ModelFamily::Anima;

    // ---- a text-encoder-only file of an SD family ----
    if (f.roots.empty() && f.sd_text_encoder) {
        if (f.te_second) return ModelFamily::SDXL;
        if (f.te_single && f.te_width == 1024) return ModelFamily::SD2;
        if (f.te_single && f.te_width == 768)  return ModelFamily::SD15;
    }
    return std::nullopt;
}

// Classify a safetensors header (already loaded as JSON): the kind of file, a
// checkpoint's markers, a LoRA's architecture.
//   SDXL:    has conditioner.embedders.0 AND .1 (or label_emb in the UNet)
//   SD1.5:   has cond_stage_model.* (single CLIP-L) and model.diffusion_model.*
//   a LoRA:  has an adapter's factor tensors and no model.diffusion_model.* keys;
//            its architecture is lora_family()'s, or none.
// ComfyUI-native and diffusers SD-family LoRA keys are rewritten to their kohya
// form first (comfy_lora_key_to_kohya), so every SD spelling is read as one.
// When the result is Unknown, `unknown_reason` says why, for the scan warning.
void classify(const nlohmann::json& header, Classification& out, std::string& unknown_reason) {
    bool has_unet_keys = false;
    bool has_sdxl_clip_g = false;
    bool has_sdxl_label_emb = false;
    bool has_sd15_cond_stage = false;
    LoraFacts lora;                // what the file has of a LoRA (lora_family)

    // Z-Image discriminators:
    bool zi_dit_x_embedder = false;     // S3-DiT signature: top-level x_embedder.weight
    bool zi_dit_refiner    = false;     // noise_refiner.* or context_refiner.*
    bool zi_vae_decoder    = false;     // top-level decoder.conv_in.* (no SGM prefix)
    int  zi_vae_latent_ch  = -1;        // from decoder.conv_in.weight shape[1]
    bool zi_qwen3_embed    = false;     // model.embed_tokens.weight present
    int  zi_qwen3_vocab    = -1;        // from model.embed_tokens.weight shape[0]
    // MOSS-Image: the DiT's shared_block_modulation + fused block projections,
    // and the Qwen3.5 language model's Gated DeltaNet projection.
    bool moss_dit_modulation = false;
    bool moss_dit_proj = false;
    bool moss_dit_qkv = false;     // the fused q/k/v the loader requires
    bool moss_te_deltanet = false;

    // Flux2 (klein 9b/4b) signatures.
    bool flux2_dit_doubleblocks = false;   // double_blocks.0.img_attn.qkv.weight
    bool flux2_dit_singleblocks = false;   // single_blocks.0.linear1.weight
    bool flux2_dit_img_in       = false;   // img_in.weight with in_channels=128
    bool flux2_vae_bn           = false;   // bn.running_mean (128-d, post-shuffle)
    bool flux2_vae_z32          = false;   // decoder.conv_in.weight with z_channels=32
    bool flux2_vae_quant_conv   = false;   // quant_conv [64,64,1,1]
    int  qwen3_hidden           = 0;       // distinguishes 4B (2560), 8B (4096), 0.6B (1024)

    // Anima (Cosmos-Predict2-2B) signatures.
    bool anima_dit_llm_adapter = false;    // model.diffusion_model.llm_adapter.* (unique to Anima)
    bool anima_vae_conv2       = false;    // bare top-level conv2.weight (Wan 2.1 VAE root)

    // Wan 2.2 TI2V-5B (video) signatures.
    bool wan_dit_patch_embed = false;      // bare patch_embedding.weight (5-D Conv3d, root level)
    // ---- LTX-2.3 markers. Each is unique to exactly one of the four files. ----
    bool ltx_dit_connector = false;   // model.diffusion_model.video_embeddings_connector.*
    bool ltx_tae_enc0      = false;   // encoder.0.weight with 48 in-channels (3 * patch^2)
    bool ltx_gemma_spiece  = false;   // the embedded SentencePiece model
    bool ltx_gemma_embed   = false;   // model.embed_tokens.weight [262208, 3840] — Gemma 3 12B
    bool ltx_text_proj     = false;   // text_embedding_projection.video_aggregate_embed.*
    // MiniMax-H3. Each of the four files has ONE key that no other checkpoint in
    // the tree carries, which is what makes the classification safe to run early.
    bool h3_dit_audio_out  = false;   // final_layer.audio_out.weight (packed AV DiT)
    bool h3_te_deepstack   = false;   // visual.deepstack_merger_list.* (Qwen3-VL)
    bool h3_vvae_registers = false;   // decoder.register_tokens (ViT3D decoder)
    bool h3_avae_snake     = false;   // decoder.resblocks.*.activations.*.act.beta
    bool wan_vae_z48         = false;      // bare conv2.weight with 48 out-channels (Wan 2.2 z_dim)
    bool umt5_shared_vocab   = false;      // shared.weight [256384, 4096] — umT5-XXL, unique vocab
    for (auto it = header.begin(); it != header.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const auto comfy = comfy_lora_key_to_kohya(it.key());
        const std::string& k = comfy ? *comfy : it.key();
        lora.note(k, it.value());
        if (k == "v_pred")  out.sdxl_v_pred = true;
        if (k == "ztsnr")   out.sdxl_ztsnr = true;

        if (k.rfind("model.diffusion_model.", 0) == 0) {
            has_unet_keys = true;
            if (k.rfind("model.diffusion_model.label_emb.", 0) == 0) {
                has_sdxl_label_emb = true;
            }
        }
        if (k.rfind("conditioner.embedders.1.", 0) == 0)   has_sdxl_clip_g = true;
        if (k.rfind("cond_stage_model.", 0) == 0)          has_sd15_cond_stage = true;

        // Z-Image DiT signatures. Two file variants exist in the wild:
        //   * Comfy-Org split files: bare keys (e.g. "x_embedder.weight")
        //   * ComfyUI full-checkpoint / FP8 variants: "model.diffusion_model." prefix
        const auto matches_dit_x = (k == "x_embedder.weight" || k == "x_embedder.bias" ||
                                    k == "model.diffusion_model.x_embedder.weight" ||
                                    k == "model.diffusion_model.x_embedder.bias");
        const auto matches_dit_refiner = (k.rfind("noise_refiner.", 0) == 0 ||
                                          k.rfind("context_refiner.", 0) == 0 ||
                                          k.rfind("model.diffusion_model.noise_refiner.", 0) == 0 ||
                                          k.rfind("model.diffusion_model.context_refiner.", 0) == 0);
        if (matches_dit_x)       zi_dit_x_embedder = true;
        if (matches_dit_refiner) zi_dit_refiner    = true;

        // Z-Image (Flux) VAE: top-level decoder.* without first_stage_model prefix.
        if (k == "decoder.conv_in.weight") {
            zi_vae_decoder = true;
            zi_vae_latent_ch = shape_at(it.value(), 1);  // [out, in, k, k]
        }
        if (k.rfind("decoder.", 0) == 0 || k.rfind("encoder.", 0) == 0) {
            // Could be Flux VAE — promotes if we also have the conv_in signature.
            if (k == "decoder.conv_in.weight" || k == "encoder.conv_in.weight") {
                if (!zi_vae_decoder && k == "decoder.conv_in.weight") {
                    zi_vae_decoder = true;
                    zi_vae_latent_ch = shape_at(it.value(), 1);
                }
            }
        }

        // Qwen3 text encoder. hidden_size distinguishes the variants:
        //   2560 → Qwen3-4B → Z-Image
        //   4096 → Qwen3-8B → Flux2
        if (k == "model.embed_tokens.weight") {
            zi_qwen3_embed = true;
            zi_qwen3_vocab = shape_at(it.value(), 0);
            qwen3_hidden   = shape_at(it.value(), 1);
        }

        // ---- Flux2 (klein) DiT signatures ----
        if (k.rfind("double_blocks.", 0) == 0 &&
            k.find(".img_attn.qkv.weight") != std::string::npos)
        {
            flux2_dit_doubleblocks = true;
        }
        if (k.rfind("single_blocks.", 0) == 0 &&
            k.find(".linear1.weight") != std::string::npos)
        {
            flux2_dit_singleblocks = true;
        }
        if (k == "img_in.weight" && shape_at(it.value(), 1) == 128) {
            flux2_dit_img_in = true;
        }

        // ---- Flux2 VAE signatures ----
        // bn.running_mean is a 128-d (post-pixel-shuffle channel count)
        // running stat — no Z-Image VAE has this, so it's the strongest
        // single signal.
        if (k == "bn.running_mean" && shape_at(it.value(), 0) == 128) {
            flux2_vae_bn = true;
        }
        if (k == "decoder.conv_in.weight" && shape_at(it.value(), 1) == 32) {
            flux2_vae_z32 = true;
        }
        if (k == "quant_conv.weight" && shape_at(it.value(), 0) == 64) {
            flux2_vae_quant_conv = true;
        }

        // ---- Anima (Cosmos-Predict2-2B) signatures ----
        // The in-DiT llm_adapter is unique to Anima. ComfyUI checkpoints carry
        // it under model.diffusion_model. (so the DiT must be classified BEFORE
        // the SDXL has_unet_keys fallback); the trainer's native export uses
        // net., and prefix-stripped ComfyUI saves use bare keys. Adding net. and
        // bare keys needs no classifier-version bump: no file in either layout
        // had been scanned anywhere before it was recognised.
        if (k.rfind("model.diffusion_model.llm_adapter.", 0) == 0 ||
            k.rfind("net.llm_adapter.", 0) == 0 ||
            k.rfind("llm_adapter.", 0) == 0) {
            anima_dit_llm_adapter = true;
        }
        // Qwen-Image VAE (= Wan 2.1) has bare-key conv1/conv2 at the root — no
        // other VAE in the tree has a top-level conv2.weight.
        if (k == "conv2.weight") {
            anima_vae_conv2 = true;
            // ...and so does the Wan 2.2 3D VAE, which is the SAME topology one
            // generation on. The ONLY thing that separates them is the latent
            // width: Wan 2.1 / Qwen-Image is 16 channels, Wan 2.2 is 48. Without
            // this the Wan VAE classifies as AnimaVAE and the Anima bundle picks
            // it up, which fails deep inside the decoder with a shape mismatch.
            if (shape_at(it.value(), 0) == 48) wan_vae_z48 = true;
        }

        // ---- Wan 2.2 TI2V-5B signatures ----
        // The Wan DiT's patch embed is a ROOT-level Conv3d — no `model.` and no
        // `model.diffusion_model.` prefix — which no other checkpoint in the tree
        // has, so one key settles it.
        if (k == "patch_embedding.weight") wan_dit_patch_embed = true;
        if (k.rfind("model.diffusion_model.video_embeddings_connector.", 0) == 0)
            ltx_dit_connector = true;
        if (k == "spiece_model") ltx_gemma_spiece = true;
        if (k == "final_layer.audio_out.weight")   h3_dit_audio_out  = true;
        if (k.rfind("visual.deepstack_merger_list.", 0) == 0) h3_te_deepstack = true;
        if (k == "decoder.register_tokens")        h3_vvae_registers = true;
        if (k.rfind("decoder.resblocks.", 0) == 0 &&
            k.size() > 9 && k.compare(k.size() - 9, 9, ".act.beta") == 0)
            h3_avae_snake = true;
        // spiece_model ALONE is not enough: umT5-XXL embeds one too, and the LTX
        // branch runs before Wan, so keying on it stole Wan's text encoder and
        // broke every Wan job with "no umT5-XXL text encoder in registry". Pair
        // it with Gemma 3 12B's own embedding shape.
        if (k == "model.embed_tokens.weight" && shape_at(it.value(), 1) == 3840)
            ltx_gemma_embed = true;
        if (k.rfind("text_embedding_projection.video_aggregate_embed.", 0) == 0)
            ltx_text_proj = true;
        // The TAE's first conv takes 48 in-channels (3 * patch^2, patch 4),
        // which no other encoder.0 in the tree does.
        if (k == "encoder.0.weight" && shape_at(it.value(), 1) == 48)
            ltx_tae_enc0 = true;
        // umT5-XXL: the 256384-entry sentencepiece vocab is unique here (every
        // Qwen3 encoder is 151936), and 4096-d pins it to the XXL.
        if (k == "shared.weight" && shape_at(it.value(), 0) == 256384
                                 && shape_at(it.value(), 1) == 4096) {
            umt5_shared_vocab = true;
        }
        // ---- MOSS-Image markers ----
        {
            std::string_view kv(k);
            for (const std::string_view prefix : {"", "diffusion_model.", "model.diffusion_model."}) {
                if (kv.substr(0, prefix.size()) != prefix) continue;
                const auto rest = kv.substr(prefix.size());
                if (rest == "shared_block_modulation.weight") moss_dit_modulation = true;
                if (rest == "layers.0.proj.qkv.weight") moss_dit_qkv = true;
                if (rest == "layers.0.proj.ffn_up_gate.weight") moss_dit_proj = true;
            }
            if (k == "model.language_model.layers.0.linear_attn.in_proj_qkv.weight") moss_te_deltanet = true;
        }

    }

    // ---- MOSS-Image classification: before Z-Image, whose LoRA test
    // (diffusion_model.layers.N...lora_A) a MOSS ai-toolkit LoRA also passes. ----
    if (moss_dit_modulation && moss_dit_proj && moss_dit_qkv) { out.kind = ModelKind::MossDiT; return; }
    if (moss_dit_modulation && moss_dit_proj) {
        // A MOSS DiT with separate q/k/v (no fused layers.0.proj.qkv): the
        // loader reads the fused layout only. Declined, never another family.
        out.kind = ModelKind::Unknown;
        unknown_reason = "MOSS-Image DiT with unfused q/k/v (only the fused proj.qkv layout is supported)";
        return;
    }
    if (moss_te_deltanet) { out.kind = ModelKind::MossTextEncoder; return; }

    // ---- A LoRA: a file with an adapter's factor tensors and no UNet of its
    // own. Before every checkpoint and component branch below (none of those
    // files has a factor), and whatever its architecture: one this daemon runs,
    // one it does not, or one no test knows (unset, never a default). It is
    // listed with what it is; the bot and the job gate refuse it where it does
    // not fit. ----
    if (lora.has_factor && !has_unet_keys) {
        out.lora_arch = lora_family(lora);
        // An adapter no test knows is a LoRA only when it is at least an SD
        // family's (a UNet's blocks, an SD text encoder: SDXL, SD 1 or SD 2,
        // undecided between them). It then has no architecture and goes where
        // the old default let it, an SD UNet job. Any other adapter nothing
        // here recognises (of a language model, a ControlNet, an architecture
        // not in the table) is no LoRA to offer: it would be listed, reach a
        // job and do nothing there.
        if (out.lora_arch || lora.sd_family()) {
            out.kind = ModelKind::LoRA;
        } else {
            out.kind = ModelKind::Unknown;
            unknown_reason = "an adapter of no architecture a test here knows";
        }
        return;
    }

    // ---- Flux2 (klein) classification — must come BEFORE Z-Image since
    // the Qwen3-8B file shares the same `model.embed_tokens.weight` key
    // as Z-Image's Qwen3-4B (only the hidden_size differs). ----
    if (flux2_dit_doubleblocks && flux2_dit_singleblocks && flux2_dit_img_in) {
        out.kind = ModelKind::Flux2DiT;
        return;
    }
    if (flux2_vae_bn || (flux2_vae_z32 && flux2_vae_quant_conv)) {
        out.kind = ModelKind::Flux2VAE;
        return;
    }
    if (zi_qwen3_embed && zi_qwen3_vocab == 151936 && qwen3_hidden == 4096) {
        out.kind = ModelKind::Flux2TextEncoder;
        return;
    }

    // ---- MiniMax-H3 classification. Each test keys on a tensor unique to that
    // file, so ordering against the other families is not load-bearing — but it
    // sits before LTX because H3's video VAE also has bare decoder.* roots. ----
    if (h3_dit_audio_out)  { out.kind = ModelKind::H3DiT;         return; }
    if (h3_te_deepstack)   { out.kind = ModelKind::H3TextEncoder; return; }
    if (h3_vvae_registers) { out.kind = ModelKind::H3VideoVAE;    return; }
    if (h3_avae_snake)     { out.kind = ModelKind::H3AudioVAE;    return; }

    // ---- LTX-2.3 classification. BEFORE Wan: the LTX text encoder is a Gemma
    // checkpoint that would otherwise fall through to generic sniffing, and the
    // TAE's bare encoder.N/decoder.N roots are shared with other tiny AEs. ----
    if (ltx_dit_connector) { out.kind = ModelKind::LtxDiT;            return; }
    if (ltx_text_proj)     { out.kind = ModelKind::LtxTextProjection; return; }
    if (ltx_gemma_spiece && ltx_gemma_embed)
                           { out.kind = ModelKind::LtxTextEncoder;    return; }
    if (ltx_tae_enc0)      { out.kind = ModelKind::LtxTAE;            return; }

    // ---- Wan REJECTION, not classification (plan section 0.7) ----
    //
    // The Wan kinds are gone with the family. The DETECTORS are not, and must
    // not be: they are what stops a Wan file being mistaken for something we do
    // still run. The Wan 2.2 VAE and the Anima (Wan 2.1) VAE share the bare
    // conv1/conv2 root and differ only in latent width (48 vs 16), so deleting
    // the z48 test does not make the Wan VAE unclassifiable -- it makes it
    // classify as AnimaVAE, get picked up by an Anima bundle, and fail deep
    // inside the decoder with a shape mismatch. Likewise umT5-XXL embeds a
    // SentencePiece model and would otherwise drift toward the LTX Gemma
    // branch's `spiece_model` marker.
    //
    // So each still matches, and each returns Unknown: recognised, and
    // deliberately not offered. That is a file the burrow declines to advertise,
    // which is the loud-and-early failure the removal is for.
    // (A Wan LoRA is not one of them: it is a LoRA of the architecture "wan",
    // reported as that above.)
    if (wan_dit_patch_embed || wan_vae_z48 || umt5_shared_vocab) {
        out.kind = ModelKind::Unknown;
        unknown_reason = "Wan 2.x file (family retired; declined on purpose)";
        return;
    }

    // ---- Anima (Cosmos-Predict2-2B) classification — before Z-Image and the
    // SDXL has_unet_keys fallback (the DiT lives under model.diffusion_model.). ----
    if (anima_dit_llm_adapter) {
        out.kind = ModelKind::AnimaDiT;
        return;
    }
    if (anima_vae_conv2) {
        out.kind = ModelKind::AnimaVAE;
        return;
    }
    if (zi_qwen3_embed && zi_qwen3_vocab == 151936 && qwen3_hidden == 1024) {
        out.kind = ModelKind::AnimaTextEncoder;
        return;
    }

    // ---- Z-Image classification ----
    if (zi_dit_x_embedder || zi_dit_refiner) {
        out.kind = ModelKind::ZImageDiT;
        return;
    }
    if (zi_vae_decoder && zi_vae_latent_ch == 16) {
        out.kind = ModelKind::ZImageVAE;
        return;
    }
    if (zi_qwen3_embed && zi_qwen3_vocab == 151936) {
        out.kind = ModelKind::ZImageTextEncoder;
        return;
    }

    // ---- SDXL / SD 1.5 checkpoints ----
    if (has_unet_keys && (has_sdxl_clip_g || has_sdxl_label_emb)) {
        out.kind = ModelKind::SDXLCheckpoint;
    } else if (has_unet_keys && has_sd15_cond_stage) {
        out.kind = ModelKind::SD15Checkpoint;
    } else if (has_unet_keys) {
        out.kind = ModelKind::SDXLCheckpoint;
    } else {
        out.kind = ModelKind::Unknown;
        unknown_reason = "no supported model key layout, and no adapter factor tensors";
    }
}

}  // namespace

Classification classify_safetensors_header(const nlohmann::json& header, std::string& unknown_reason) {
    Classification out;
    classify(header, out, unknown_reason);
    return out;
}

Classification classify_safetensors_header_text(std::string_view header_json, std::string& unknown_reason) {
    const auto header = parse_safetensors_metadata(header_json);
    if (!header.is_object() || header.empty()) throw std::runtime_error("not a safetensors header");
    return classify_safetensors_header(header, unknown_reason);
}

Classification classify_safetensors_file(const std::filesystem::path& path, std::string& unknown_reason) {
    const auto version = FileVersion::read(path);
    if (!version) throw std::runtime_error("cannot be read");
    std::uint64_t header_bytes = 0;
    const auto header = read_safetensors_header(path, header_bytes, *version);
    if (header.empty()) throw std::runtime_error("not a safetensors file with a readable header");
    return classify_safetensors_header(header, unknown_reason);
}

ModelRegistry::ModelRegistry(Config cfg) : cfg_(std::move(cfg)) {
    for (const auto& root : cfg_.roots) {
        if (root.role == RootRole::Loras) lora_dirs_.push_back(root.path);
        if (root.role == RootRole::Moss) moss_dirs_.push_back(root.path);
        if (side_role(root.role)) {
            if (auto prefix = dir_prefix(root.path.lexically_normal()); !prefix.empty())
                side_root_prefixes_.push_back(std::move(prefix));
        }
    }
    for (const auto& file : cfg_.named_files) named_paths_.insert(file.string());
    for (const auto& root : cfg_.roots)
        if (!side_role(root.role) && under_side_root(root.path))
            spdlog::error("registry: {} lies inside a directory of side units and is NOT walked as a model "
                          "directory: give it a place of its own", root.path.string());
    for (const auto& root : cfg_.roots) {
        if (root.role != RootRole::Loras && root.role != RootRole::Embeddings) continue;
        for (const auto& spelling : {root.path, root.path.lexically_normal()}) {
            std::string prefix = dir_prefix(spelling);
            if (prefix.empty()) continue;
            if (std::none_of(visibility_roots_.begin(), visibility_roots_.end(),
                             [&](const VisibilityRoot& known) { return known.prefix == prefix; }))
                visibility_roots_.push_back({std::move(prefix), root.role == RootRole::Loras});
        }
    }
    // FpCaches are created lazily per-subdirectory during scan(). This way
    // /loras/style/.fpcache and /loras/character/.fpcache are independent
    // files — moving or renaming a category subtree never invalidates the
    // fingerprints of other categories.
}

bool ModelRegistry::publish_name_locked(const std::shared_ptr<ModelEntry>& e,
                                        std::vector<ModelReady>& promoted) {
    const auto name = name_key(*e);
    // A NAME BELONGS TO A READY ENTRY ONLY (plan Tier 3, E1): a file that is not hashed and read by this
    // classifier does not exist to a lookup by name, so no caller tests a status after one.
    const bool checkpoint = checkpoint_kind(e->kind) && e->status == HashStatus::Ready;
    const bool lora = e->kind == ModelKind::LoRA && e->status == HashStatus::Ready;
    if (!checkpoint) withdraw_name_locked(false, name, e, promoted);
    if (!lora) withdraw_name_locked(true, name, e, promoted);
    if (!checkpoint && !lora) return true;

    auto& names = lora ? lora_by_lname_ : ckpt_by_lname_;
    const auto [owner, inserted] = names.try_emplace(name, e);
    if (inserted || owner->second == e) return true;
    auto& waiters = (lora ? lora_name_waiters_ : ckpt_name_waiters_)[name];
    if (std::none_of(waiters.begin(), waiters.end(), [&e](const auto& waiter) {
            return waiter.lock() == e;
        })) waiters.push_back(e);
    return false;
}

namespace {
// The same bytes: the version hashes were computed at, and the file as it is now. A link or rename
// since moves the change time only.
bool same_written_bytes(const FileVersion& now, const FileVersion& hashed) {
    return now.device == hashed.device && now.inode == hashed.inode && now.size == hashed.size &&
           now.modified.tv_sec == hashed.modified.tv_sec && now.modified.tv_nsec == hashed.modified.tv_nsec;
}

// THE FILE IDENTITY BY WHAT HAPPENED TO IT. After a write (a close after writing, or a path that exists
// again after its removal) the change time counts too: a rewrite in place that restores the size and the
// modification time (cp --preserve, rsync -t --inplace) moves only it, and so does a removed file's
// recycled inode. After a link, rename or chmod it does not: those move the change time only.
bool same_file(const FileVersion& now, const FileVersion& recorded, bool written) {
    return written ? now == recorded : same_written_bytes(now, recorded);
}
}  // namespace

void ModelRegistry::withdraw_name_locked(bool lora, const std::string& name,
                                         const std::shared_ptr<ModelEntry>& e,
                                         std::vector<ModelReady>& promoted) {
    auto& names = lora ? lora_by_lname_ : ckpt_by_lname_;
    auto& waiters = lora ? lora_name_waiters_ : ckpt_name_waiters_;
    const auto owner = names.find(name);
    const bool departing_owner = owner != names.end() && owner->second == e;
    const auto pending = waiters.find(name);
    if (pending == waiters.end()) {
        if (departing_owner) names.erase(owner);
        return;
    }

    auto& candidates = pending->second;
    // Mutable entry fields and by_path_ are inspected only under mu_. Weak
    // references never keep a removed model alive and cannot authorize a new
    // entry that happens to reuse its path or display name.
    std::erase_if(candidates, [&](const auto& weak) {
        const auto candidate = weak.lock();
        if (!candidate || candidate == e || candidate->status != HashStatus::Ready ||
            name_key(*candidate) != name ||
            (lora ? candidate->kind != ModelKind::LoRA : !checkpoint_kind(candidate->kind)))
            return true;
        const auto live = by_path_.find(candidate->path.string());
        return live == by_path_.end() || live->second != candidate;
    });

    if (departing_owner) {
        // (every candidate left is Ready: the erase above)
        const auto next = candidates.begin();
        if (next == candidates.end()) {
            names.erase(owner);
        } else {
            const auto replacement = next->lock();
            promoted.push_back(ModelReady{replacement->name, replacement->path.string(), replacement->ns});
            owner->second = replacement;
            candidates.erase(next);
        }
    }
    if (candidates.empty()) waiters.erase(pending);
}

void ModelRegistry::publish_name_promotions(const std::vector<ModelReady>& promoted) {
    if (EventBus* bus = bus_.load(std::memory_order_acquire))
        for (const auto& ready : promoted) bus->publish(ready);
}

FpCache* ModelRegistry::cache_for_dir(const std::filesystem::path& dir) {
    const std::string key = dir.string();
    std::lock_guard lk(caches_mu_);
    auto it = dir_to_cache_.find(key);
    if (it != dir_to_cache_.end()) return it->second;
    auto c = std::make_unique<FpCache>(dir);
    c->load();
    FpCache* raw = c.get();
    dir_to_cache_[key] = raw;
    caches_.push_back(std::move(c));
    return raw;
}

std::optional<std::string> ModelRegistry::file_extra(
    const std::filesystem::path& file, const std::string& key) {
    FpCache* c = cache_for_dir(file.parent_path());
    if (!c) return std::nullopt;
    auto row = c->get(file.filename().string());
    if (!row) return std::nullopt;
    auto it = row->extras.find(key);
    if (it == row->extras.end()) return std::nullopt;
    return it->second;
}

void ModelRegistry::set_file_extra(const std::filesystem::path& file,
                                   const std::string& key, const std::string& value) {
    if (FpCache* c = cache_for_dir(file.parent_path()))
        c->set_extra(file.filename().string(), key, value);
}

ModelRegistry::~ModelRegistry() {
    // The flag write must happen UNDER q_mu_, even though stopping_ is atomic.
    // Atomicity does not close the evaluate-then-enqueue window in the hasher's
    // wait: a notify_all from a thread that never held q_mu_ can land after the
    // waiter tested the predicate and before it registered on the condvar.
    // Nothing else pushes to the queues during teardown, so that lost wakeup means
    // the join below never returns.
    { std::lock_guard<std::mutex> lk(q_mu_); stopping_ = true; }
    q_cv_.notify_all();
    // The discovery walk FIRST: it feeds the hash queue, so joining the
    // hashers while it is still enqueuing would race teardown. It is also a
    // joinable member — destroying one is std::terminate, so this join is not
    // optional. The walk polls stopping_ once per directory entry, so it
    // unwinds within one entry rather than making the restart wait out a
    // 35,640-file tier; the same flag stops the hashers draining behind it.
    //
    // Residual risk, stated rather than papered over: the poll sits BETWEEN
    // entries, so it cannot interrupt a blocking syscall already in flight.
    // A genuinely stalled mount can still hold this join for as long as the
    // kernel holds that stat(). Bounding that needs async or timeout-wrapped
    // I/O, which the walk does not have; what is fixed is the common case,
    // where the wait was the whole remaining tier rather than one entry.
    if (scan_thread_.joinable()) scan_thread_.join();
    for (auto& t : hashers_) if (t.joinable()) t.join();
    reconcile_cv_.notify_all();
    if (reconcile_thread_.joinable()) reconcile_thread_.join();
    if (watch_thread_.joinable()) watch_thread_.join();
    if (inotify_fd_ >= 0) ::close(inotify_fd_);
}

void ModelRegistry::attach(EventBus& bus) {
    bus_.store(&bus, std::memory_order_release);
    // Replay-on-attach: if start() already discovered files, publish them
    // now so the late-attached subscriber catches up. Hot-reload code
    // paths will publish in real time once added.
    std::shared_lock lock(mu_);
    for (const auto& [path, e] : by_path_) {
        bus.publish(ModelDiscovered{
            /*family=*/std::string{}, /*subkind=*/std::string{},
            /*label=*/e->path.stem().string(), /*path=*/path});
    }
}

void ModelRegistry::start() {
    if (started_.exchange(true)) return;

    // HASHERS FIRST, THEN DISCOVERY, AND DISCOVERY OFF THE STARTUP PATH.
    //
    // This used to scan every configured directory synchronously, publish, and
    // only then start the hashers — all inside the Dispatcher constructor,
    // which runs ~1000 lines before HttpServer is created. So the daemon did
    // not LISTEN until the whole library had been walked. On maltose's 2.4 TB
    // tree (7,195 LoRAs on a 16M-recordsize dataset with primarycache=metadata,
    // where reading one file header pulls a full 16 MiB record off raidz2) that
    // was 15+ minutes of a burrow that was up, healthy, and completely
    // invisible to the bot. The old comment here claimed "stats are cheap, no
    // I/O reads on file bodies yet"; that is false the moment an fpcache misses.
    //
    // Three properties now hold:
    //   1. DISCOVERY, SCAN AND HASH OVERLAP. The hashers are running before the
    //      first directory is walked, so each entry starts hashing the moment
    //      it is queued instead of waiting for the last directory to finish.
    //   2. CHECKPOINTS FIRST, LORAS LAST. A LoRA is useless without the
    //      checkpoint it applies to, and the LoRA set is the overwhelming bulk
    //      of the tree (1.4 TB of the 2.4 TB here). Walking it first delayed
    //      every generate on the burrow behind files no job could use yet.
    //   3. SERVE THE INSTANT A MODEL IS READY. Each tier publishes its
    //      ModelDiscovered events as soon as that tier is walked, rather than
    //      one batch at the very end, so a checkpoint that is already cached
    //      is advertised while the LoRA walk is still running.
    for (int i = 0; i < std::max(1, cfg_.hasher_threads); ++i) {
        hashers_.emplace_back(&ModelRegistry::hasher_loop, this);
    }

    // THE SIDE ROOTS ARE WALKED HERE, before start() returns: a handful of small directories, and what
    // they hold decides structure the caller builds at once (which card is a tagging card, which cache
    // a pinned name is for). Only the walk: a unit with no cache row is hashed by the hashers above.
    for (const auto& root : cfg_.roots) {
        if (!walked_at_start(root.role)) continue;
        try {
            scan_root(root);
        } catch (const std::exception& ex) {
            spdlog::error("registry: scan of {} aborted: {} — everything under it is MISSING until rescanned",
                          root.path.string(), ex.what());
        } catch (...) {
            spdlog::error("registry: scan of {} aborted on a non-std exception — everything under it is "
                          "MISSING until rescanned", root.path.string());
        }
    }

    scan_thread_ = std::thread([this] {
        // Completion on EVERY exit path, including one taken by a throw.
        //
        // An earlier version stored the flag at the bottom of the body and
        // claimed that covered everything. It did not: only the per-directory
        // scan_directory calls were guarded, while publish_new() and the final
        // tally allocate and take locks outside any net. A bad_alloc from one
        // of those under host pressure -- routine on these boxes while walking
        // a 35,640-file library -- would escape the thread entry function and
        // terminate the daemon, or, if swallowed higher up, leave the flag
        // false for the life of the process so every lookup miss bounced as
        // capacity forever. A destructor cannot be skipped, so the guarantee
        // lives in one.
        struct DoneGuard {
            std::atomic<bool>& flag;
            ~DoneGuard() { flag.store(true, std::memory_order_release); }
        } done_guard{discovery_done_};

        const auto t0 = std::chrono::steady_clock::now();

        // Publish what a tier discovered, immediately after walking it.
        // Snapshot under the shared lock and publish outside it: a subscriber
        // that calls back into the registry would otherwise self-deadlock.
        std::unordered_set<std::string> published;
        const auto publish_new = [&] {
            std::vector<std::pair<std::string, std::string>> fresh;   // path, label
            {
                std::shared_lock lock(mu_);
                for (const auto& [path, e] : by_path_) {
                    if (published.count(path)) continue;
                    fresh.emplace_back(path, e->path.stem().string());
                }
            }
            for (auto& [path, label] : fresh) published.insert(path);
            if (EventBus* bus = bus_.load(std::memory_order_acquire)) {
                for (auto& [path, label] : fresh) {
                    bus->publish(ModelDiscovered{
                        /*family=*/std::string{}, /*subkind=*/std::string{},
                        /*label=*/label, /*path=*/path});
                }
            }
        };

        // EXCEPTION NET, same argument as hasher_loop's.
        //
        // The walk crosses live, mutable, multi-terabyte storage: a directory
        // can be renamed or chmod'd out from under the iterator by an rsync or
        // an operator mid-walk, and std::filesystem then throws. An exception
        // escaping a thread entry function is std::terminate. That was
        // survivable while this ran in the constructor -- it killed a daemon
        // that was not yet serving, and systemd restarted it. Now it runs
        // ALONGSIDE live GPU work, so one flaky directory anywhere in the tree
        // would take down every in-flight job on the box. One poisonous
        // directory must cost us that directory, never the process.
        const auto walk = [this](const RegistryRoot& root) {
            if (stopping_.load(std::memory_order_acquire)) return;
            try {
                scan_root(root);
            } catch (const std::exception& ex) {
                spdlog::error("registry: scan of {} aborted: {} — models under it "
                              "will be MISSING from the catalog until rescanned",
                              root.path.string(), ex.what());
            } catch (...) {
                spdlog::error("registry: scan of {} aborted on a non-std exception", root.path.string());
            }
        };

        // Outer net around the tiers themselves, not just each directory.
        // publish_new() and the closing tally allocate and take locks; a throw
        // from either is still a throw out of a thread entry function, which
        // is std::terminate with live GPU work on the box.
        try {
        // THE ROOTS IN THEIR ORDER (Config::roots): checkpoints, which a generate needs; the other
        // families' files; the side kinds; LoRAs ALWAYS LAST, the bulk of the tree and unusable without
        // a checkpoint. Each role's files are published when that role has been walked.
        for (std::size_t i = 0; i < cfg_.roots.size(); ++i) {
            if (walked_at_start(cfg_.roots[i].role)) continue;   // (walked before this thread began)
            walk(cfg_.roots[i]);
            if (i + 1 < cfg_.roots.size() && cfg_.roots[i + 1].role == cfg_.roots[i].role) continue;
            publish_new();
            if (cfg_.roots[i].role == RootRole::Checkpoints)
                spdlog::info("registry: checkpoints walked in {} ms — serving can begin",
                             std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - t0).count());
        }

        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        std::size_t total = 0, ready = 0, stale = 0;
        {
            std::shared_lock lock(mu_);
            total = by_path_.size();
            for (const auto& [_, e] : by_path_) {
                if (e->status == HashStatus::Ready) ++ready;
                if (e->status == HashStatus::Rereading) ++stale;
            }
        }
        spdlog::info("registry: discovered {} files in {} ms ({} ready from the cache, {} to hash, {} hashed but "
                     "to be classified again: NOT listed until their headers are read again)",
                     total, ms, ready, total - ready - stale, stale);

        } catch (const std::exception& ex) {
            // Deliberately does not say "the walk failed": this net also
            // covers publish_new(), so a throw from a ModelDiscovered
            // SUBSCRIBER lands here too, and blaming the scan would send the
            // next person reading this line to the wrong subsystem.
            spdlog::error("registry: discovery aborted in the walk or an event "
                          "subscriber: {} — the catalog may be incomplete until "
                          "a rescan", ex.what());
        } catch (...) {
            spdlog::error("registry: discovery aborted on a non-std exception");
        }
        // Completion is stored HERE, before anything below observes it, and
        // the guard stores it again on the way out (a throw above lands there
        // too).
        discovery_done_.store(true, std::memory_order_release);

        // THE GATES SETTLE HERE TOO -- and BEFORE the WS push below, which is
        // asynchronous and reads each card's capabilities on its own thread:
        // published first it could carry the pre-settle set (an "h3" a
        // weightless burrow is about to lose) to every bot for the session.
        // finalize_model_gates runs once at startup,
        // before this walk has reached anything, and is refreshed only when the
        // hash queue drains. On a warm box the walk is ALL cache hits -- the
        // h3 DiTs on glucose are "fpcache hit" in 0.0 ms -- so nothing is ever
        // hashed and the drain never comes. The startup pass had already
        // decided "no MiniMax-H3 DiT installed" against a registry that had
        // not looked yet, and with no refresh that verdict stood for the life
        // of the process: every boot since 03:55 logged "capability 'h3' is
        // enabled on NO worker", and the bot cancelled every H3 job with
        // "No available worker can run h3 generation".
        fire_inventory_settled();

        // Tell the WS layer the catalogue is whole so every connected bot gets
        // the complete snapshot in one go. Cache-hit entries never publish
        // ModelReady (that is a post-hash event), so without this a bot that
        // connected during the walk would only ever learn the LoRA tier
        // through a reconnect.
        if (EventBus* bus = bus_.load(std::memory_order_acquire))
            bus->publish(RegistryInventorySettled{"discovery"});

    });

    // Filesystem-watch on configured dirs. Live ModelDiscovered /
    // ModelRemoved per EXPECTATIONS.md §4. We watch the directories
    // non-recursively from inotify's perspective; the registry's
    // initial scan already enumerated all subdirs, and the watcher
    // adds them on first IN_CREATE | IN_ISDIR for new subtrees.
    inotify_fd_ = ::inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    if (inotify_fd_ >= 0) {
        // Seed watches: each configured dir and every dir under it that
        // the initial scan walked.
        std::lock_guard wlk(wd_mu_);
        for (const auto& root : cfg_.roots) {
            const auto& d = root.path;
            std::error_code ec;
            if (root.role == RootRole::Files) {
                // (a named file that appears, changes or goes is an event in its directory)
                const auto parent = d.parent_path();
                if (parent.empty() || !std::filesystem::is_directory(parent, ec)) continue;
                // (by where the directories ARE, not how they are spelled: one directory has one watch,
                // and a root's own is never taken for a named file's)
                const std::string at = dir_prefix(std::filesystem::weakly_canonical(parent, ec));
                const bool walked = std::any_of(cfg_.roots.begin(), cfg_.roots.end(), [&](const RegistryRoot& other) {
                    // (a root that is itself a link has no watch: the watcher does not follow one)
                    std::error_code oec;
                    if (other.role == RootRole::Files || std::filesystem::is_symlink(other.path, oec)) return false;
                    const std::string prefix = dir_prefix(std::filesystem::weakly_canonical(other.path, oec));
                    return !prefix.empty() && at.compare(0, prefix.size(), prefix) == 0;
                });
                if (!walked) {
                    file_root_parents_.insert(parent.string());
                    add_watch_locked(parent);
                }
                continue;
            }
            if (!std::filesystem::is_directory(d, ec)) continue;
            add_watch_tree_locked(d);
        }
        watch_thread_ = std::thread(&ModelRegistry::watch_loop, this);
    } else {
        spdlog::warn("registry: inotify_init1 failed; live model discovery disabled");
    }
    // OUTSIDE the inotify branch on purpose: when inotify is unavailable the
    // periodic sweep is the ONLY way a file added at runtime is ever seen.
    reconcile_thread_ = std::thread(&ModelRegistry::reconcile_loop, this);
}

void ModelRegistry::add_watch_tree_locked(const std::filesystem::path& dir) {
    // (a directory and every one below it: a tree made at once, as `mkdir -p ns/x/private` or a directory
    // moved in whole, has its inner directories before this watch can report them)
    // (a directory that cannot be read is passed over, not the end of the walk)
    add_watch_locked(dir);
    std::error_code ec;
    for (std::filesystem::recursive_directory_iterator it(dir, std::filesystem::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec))
        if (std::error_code dec; it->is_directory(dec)) add_watch_locked(it->path());
}

bool ModelRegistry::add_watch_locked(const std::filesystem::path& dir) {
    // Caller holds wd_mu_.
    const int wd = ::inotify_add_watch(inotify_fd_, dir.c_str(),
        IN_CREATE | IN_DELETE | IN_MOVED_TO | IN_MOVED_FROM |
        IN_CLOSE_WRITE | IN_ONLYDIR | IN_DONT_FOLLOW);
    if (wd < 0) {
        spdlog::debug("registry: inotify_add_watch({}) failed: errno {}",
                      dir.string(), errno);
        return false;
    }
    wd_to_dir_[wd] = dir.string();
    return true;
}

void ModelRegistry::watch_loop() {
    // 4 KB buffer per the inotify man page recommendation (each event
    // up to PATH_MAX + sizeof(inotify_event)).
    constexpr std::size_t kBufBytes = 8192;
    alignas(struct inotify_event) char buf[kBufBytes];
    // Files seen by the watcher but not yet queued for hashing. A transfer
    // (scp/rsync/cp) can fire IN_CREATE / IN_CLOSE_WRITE / IN_MOVED_TO while
    // the file is still being written (batch renames, staged writes), and
    // hashing a partial file fails — and a Failed entry is never retried. So
    // we hold a detected file here and only queue it once its SIZE has been
    // stable for kSettleWindow (i.e. the transfer is actually finished).
    // Touched only from this (watcher) thread, so no lock is needed.
    struct Settle {
        std::uint64_t                          size = 0;
        std::chrono::steady_clock::time_point  last_change{};
        bool                                   announced = false;
    };
    std::unordered_map<std::string, Settle> settling;
    constexpr auto kSettleWindow = std::chrono::milliseconds(2000);

    auto sweep_settled = [&]() {
        const auto now = std::chrono::steady_clock::now();
        for (auto it = settling.begin(); it != settling.end(); ) {
            const std::string path = it->first;
            std::error_code ec;
            if (!std::filesystem::is_regular_file(path, ec)) {
                it = settling.erase(it);            // vanished before it settled
                continue;
            }
            const auto sz = static_cast<std::uint64_t>(
                std::filesystem::file_size(path, ec));
            if (ec) { ++it; continue; }
            if (sz != it->second.size) {            // still growing → reset timer
                it->second.size = sz;
                it->second.last_change = now;
                ++it;
                continue;
            }
            if (now - it->second.last_change < kSettleWindow) { ++it; continue; }

            // Size held steady for the whole window → transfer finished. NOW
            // register + queue it for hashing (the path that used to run
            // inline on the inotify event).
            auto fp = std::filesystem::path(path);
            auto ns = admitted_namespace(fp);
            if (!ns) { it = settling.erase(it); continue; }
            auto e  = std::make_shared<ModelEntry>();
            e->path       = fp;
            e->ns         = std::move(*ns);
            e->name       = fp.stem().string();
            e->size_bytes = sz;
            e->mtime_ns   = file_mtime_ns(fp);
            e->file_version = FileVersion::read(fp);
            const std::string discovered_name = e->name;
            e->status     = HashStatus::Pending;
            e->kind       = ModelKind::Unknown;
            {
                std::unique_lock lk(mu_);
                if (by_path_.contains(path)) { it = settling.erase(it); continue; }
                by_path_[path] = e;
            }
            if (EventBus* bus = bus_.load(std::memory_order_acquire)) {
                bus->publish(ModelDiscovered{
                    /*family=*/std::string{}, /*subkind=*/std::string{},
                    /*label=*/discovered_name, /*path=*/path});
            }
            spdlog::info("registry: '{}' settled ({:.1f} MiB) — queued for hashing",
                         discovered_name, sz / 1048576.0);
            {
                std::lock_guard qlk(q_mu_);
                enqueue_locked(e, /*reread=*/false);
            }
            q_cv_.notify_one();
            note_hash_enqueued();
            it = settling.erase(it);
        }
    };

    // Purge all maps for a path + publish ModelRemoved. Reused by a plain
    // IN_DELETE, an unpaired IN_MOVED_FROM (swept), and the fallback when a
    // paired move turns out not to be an in-place LoRA rename.
    // (do_track_create, below: a removal that finds a file at the path again hands it there)
    std::function<void(const std::filesystem::path&, bool)> track_create;
    auto do_delete_path = [&](const std::filesystem::path& full) {
        const std::string spelled = full.string();
        // A FILE AT THE PATH AGAIN, written since the removal this event says. Settling: its own events
        // track it. Else it is tracked as a creation is (do_track_create: an entry of these bytes is kept,
        // one of another version, or failed, is replaced and the file settled and read, an unknown file is
        // settled and read), so no lost event (an overflow) can leave the gone file's entry for it, or no
        // entry at all.
        // (a model file only: a directory removed where a file of another name kind now is is no model's)
        if (std::error_code ec; full.extension() == ".safetensors" && std::filesystem::is_regular_file(full, ec)) {
            if (!settling.count(spelled)) track_create(full, /*written=*/true);
            return;
        }
        settling.erase(spelled);
        forget_path(spelled);
    };

    // Start (or refresh) settle-tracking for a newly-appeared .safetensors.
    // Reused by IN_CREATE / IN_CLOSE_WRITE and an unpaired IN_MOVED_TO.
    // `written`: the event says the file was written (a close after writing, a path there again after its
    // removal), so its change time counts in its identity (same_file).
    auto do_track_create = [&](const std::filesystem::path& full, bool written) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(full, ec)) return;
        Departure departure;
        auto& departed_name = departure.name;
        auto& departed_ns = departure.ns;
        auto& promoted = departure.promoted;
        {
            std::unique_lock lk(mu_);
            auto kit = by_path_.find(full.string());
            if (kit != by_path_.end()) {
                // Already tracked. Re-track if the hash FAILED, or if the FILE
                // ITSELF CHANGED under a path we already know.
                //
                // The size/mtime test is the second half. A model overwritten
                // in place -- `mv new.safetensors over/an/existing/name`, or a
                // re-download to the same path -- kept the entry from the file
                // that used to be there, so the registry served the OLD
                // sha256, the old kind and the old architecture for the new
                // bytes, permanently. It also left the moved-onto path
                // unadvertised in the one case where a relocation superseded
                // an existing entry. Nothing re-reads a path once it is
                // Ready, so nothing would ever have noticed.
                // The same FILE by same_file (after a link, rename or chmod the change time does not count;
                // after a write it does); an entry with no version is taken as changed.
                std::error_code sec;
                const auto cur_sz = std::filesystem::file_size(full, sec);
                const auto cur_mt = file_mtime_ns(full);
                const auto cur_version = FileVersion::read(full);
                const bool changed =
                    !sec && (!cur_version || !kit->second->file_version ||
                             !same_file(*cur_version, *kit->second->file_version, written) ||
                             static_cast<std::uint64_t>(cur_sz) != kit->second->size_bytes ||
                             (cur_mt != 0 && cur_mt != kit->second->mtime_ns));
                // (a failed read is retried; a defect of these very bytes is not: they are what was judged)
                const bool judged_defect = kit->second->status == HashStatus::Failed && kit->second->defect_version &&
                                           cur_version && same_file(*cur_version, *kit->second->defect_version, written);
                const bool failed = kit->second->status == HashStatus::Failed;
                // (the recorded version is never refreshed by a look that ignores the change time: a file
                // moved out of every watched place, rewritten to its old size and time, and moved back looks
                // as an untouched one does, and only the write-strict look of the removal hand-off reads it
                // again; the price is a re-read of a file moved out and back unchanged)
                if ((!failed || judged_defect) && !changed) return;
                if (changed && kit->second->status != HashStatus::Failed)
                    spdlog::info("registry: '{}' was REPLACED on disk ({} -> {} bytes) "
                                 "— re-hashing rather than serving the old identity",
                                 kit->second->name, kit->second->size_bytes,
                                 static_cast<std::uint64_t>(cur_sz));
                const auto& names = kit->second->kind == ModelKind::LoRA
                    ? lora_by_lname_ : ckpt_by_lname_;
                const auto owner = names.find(name_key(*kit->second));
                if (owner != names.end() && owner->second == kit->second) {
                    departed_name = kit->second->name;
                    departed_ns = kit->second->ns;
                }
                if (!kit->second->sha256.empty())
                    erase_index_if(by_sha256_, hash_key(*kit->second, kit->second->sha256), kit->second);
                if (!kit->second->sha256_data.empty())
                    erase_index_if(by_sha256_data_, hash_key(*kit->second, kit->second->sha256_data), kit->second);
                withdraw_name_locked(true, name_key(*kit->second), kit->second, promoted);
                withdraw_name_locked(false, name_key(*kit->second), kit->second, promoted);
                by_path_.erase(kit);
                if (failed)
                    spdlog::info("registry: '{}' failed before — "
                                 "read again once it settles", full.stem().string());
            }
        }
        publish_departure(departure);
        const auto sz = static_cast<std::uint64_t>(
            std::filesystem::file_size(full, ec));
        if (ec) return;
        auto& st = settling[full.string()];
        if (st.size != sz) {
            st.size = sz;
            st.last_change = std::chrono::steady_clock::now();
        }
        if (!st.announced) {
            st.announced = true;
            spdlog::info("registry: detected '{}' — waiting for transfer "
                         "to settle before hashing", full.stem().string());
        }
    };
    track_create = do_track_create;

    // Paired-rename tracking. `mv a b` fires IN_MOVED_FROM(a) + IN_MOVED_TO(b)
    // sharing one cookie. We park the FROM here and pair it with the TO so a
    // rename re-keys the same owner, verifies its destination version, and
    // repairs name indexes. An unpaired FROM held past the window is a real
    // move-out → delete.
    struct PendingMove {
        std::filesystem::path old_path;
        std::chrono::steady_clock::time_point ts;
    };
    std::unordered_map<std::uint32_t, PendingMove> pending_moves;
    constexpr auto kMovePairWindow = std::chrono::milliseconds(200);

    auto sweep_pending_moves = [&]() {
        const auto now = std::chrono::steady_clock::now();
        for (auto it = pending_moves.begin(); it != pending_moves.end(); ) {
            if (now - it->second.ts < kMovePairWindow) { ++it; continue; }
            do_delete_path(it->second.old_path);
            it = pending_moves.erase(it);
        }
    };

    while (!stopping_.load(std::memory_order_acquire)) {
        // Poll with a 200 ms timeout so the destructor can join us promptly,
        // and so settling files are re-checked even when no events arrive.
        struct timespec ts{0, 200 * 1000 * 1000};
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(inotify_fd_, &rfds);
        int r = ::pselect(inotify_fd_ + 1, &rfds, nullptr, nullptr,
                          &ts, nullptr);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        withdraw_unreadable();
        for (const auto& again : readable_again()) do_track_create(again, /*written=*/true);
        if (r == 0) { sweep_settled(); sweep_pending_moves(); continue; }
        ssize_t n = ::read(inotify_fd_, buf, sizeof(buf));
        if (n <= 0) { sweep_settled(); sweep_pending_moves(); continue; }
        char* p = buf;
        while (p < buf + n) {
            auto* ev = reinterpret_cast<struct inotify_event*>(p);
            p += sizeof(struct inotify_event) + ev->len;

            // THE KERNEL TELLING US IT DROPPED EVENTS.
            //
            // IN_Q_OVERFLOW carries wd = -1 and no name, so it fell into the
            // len == 0 discard below and was thrown away silently -- the one
            // notice the kernel gives that the watch is now lying about the
            // tree. A bulk copy overruns max_queued_events (16,384 by
            // default) easily, and everything past that point is simply not
            // reported. Rescan; it is the only way back to the truth.
            if (ev->mask & IN_Q_OVERFLOW) {
                spdlog::warn("registry: inotify queue OVERFLOWED — events were "
                             "dropped by the kernel, reconciling against disk");
                request_reconcile();
                continue;
            }
            if (ev->len == 0) continue;
            std::string parent;
            {
                std::lock_guard wlk(wd_mu_);
                auto it = wd_to_dir_.find(ev->wd);
                if (it == wd_to_dir_.end()) continue;
                parent = it->second;
            }
            std::filesystem::path full = std::filesystem::path(parent) / ev->name;
            const bool is_dir = (ev->mask & IN_ISDIR) != 0;
            if (file_root_parents_.count(parent) != 0 && (is_dir || !under_side_root(full))) continue;

            // Directory appeared (created or moved in) → watch it too.
            if (is_dir && (ev->mask & (IN_CREATE | IN_MOVED_TO | IN_CLOSE_WRITE))) {
                { std::lock_guard wlk(wd_mu_); add_watch_tree_locked(full); }
                // Then SCAN it. A watch only reports what happens after it is
                // installed, and a directory moved in whole (mv, or an rsync
                // staging into a temp name) already contains its files by the
                // time this event arrives -- every one of them predates the
                // watch and would never be reported. Even a plain mkdir has a
                // race between creation and the add_watch above.
                //
                // The kind comes from WHICH configured root contains it: a new
                // directory under loras/ holds LoRAs, and passing Unknown would
                // leave every file in it out of lora_by_lname_, so it would be
                // in the registry but not selectable by name -- a subtler
                // version of the same invisibility.
                // (let in-flight MOVED_FROM/MOVED_TO pairs settle first; a directory of side units is
                // found by the side roots' sweep, not by a walk of the library)
                request_reconcile(std::chrono::milliseconds(1500), /*full=*/!under_side_root(full));
                continue;
            }
            // A side root's units are several files each and are found by the sweep, which also sees
            // one changed or gone: any event under such a root asks for it.
            if (under_side_root(full)) {
                request_reconcile(std::chrono::milliseconds(1500), /*full=*/false);
                continue;
            }
            if (!is_dir && full.extension() != ".safetensors") continue;

            // --- Paired-rename handling. MOVED_FROM/MOVED_TO carry a shared
            //     cookie; everything else routes to plain create/delete. ---
            if (ev->mask & IN_MOVED_FROM) {
                // Park it — do NOT purge maps yet. The paired MOVED_TO (or the
                // sweep, if unpaired) decides rename-vs-delete.
                pending_moves[ev->cookie] =
                    PendingMove{full, std::chrono::steady_clock::now()};
                continue;
            }
            if (ev->mask & IN_MOVED_TO) {
                auto pit = pending_moves.find(ev->cookie);
                if (pit != pending_moves.end()) {
                    const std::filesystem::path old_path = pit->second.old_path;
                    pending_moves.erase(pit);

                    // BY PATH FIRST. Both full paths are in hand from the two
                    // events, so the move can be applied exactly as it
                    // happened -- including a move to another DIRECTORY,
                    // which the stem-based path below cannot express at all
                    // and which used to leave the entry pointing at a file
                    // that no longer exists.
                    if (relocate_path(old_path, full)) {
                        settling.erase(full.string());
                        continue;
                    }

                    // Same-cookie pair → a rename. Try an in-place re-key (LoRAs
                    // only, must be Ready); the new file is already on disk.
                    // rename_lora_by_stem publishes ModelRenamed itself on Ok.
                    RenameResult rr = rename_lora_by_stem(
                        old_path.stem().string(), full.stem().string(),
                        /*do_disk_rename=*/false, visibility_of(old_path).ns);
                    if (rr == RenameResult::Ok) {
                        settling.erase(full.string());   // the rename wins
                        continue;
                    }
                    // Not an in-place LoRA rename (checkpoint, not-yet-hashed,
                    // cross-dir, collision): fall back to delete-old + create-new.
                    do_delete_path(old_path);
                    do_track_create(full, /*written=*/false);
                    continue;
                }
                // Unpaired move-in (from an unwatched dir) → a genuinely new file.
                do_track_create(full, /*written=*/false);
                continue;
            }

            // Plain create (created / closed-after-write) and plain delete.
            if (ev->mask & (IN_CREATE | IN_CLOSE_WRITE))
                do_track_create(full, /*written=*/(ev->mask & IN_CLOSE_WRITE) != 0);
            if (ev->mask & IN_DELETE)
                do_delete_path(full);
        }
    }
}

void ModelRegistry::request_reconcile(std::chrono::milliseconds defer, bool full) {
    {
        std::lock_guard<std::mutex> lk(reconcile_mu_);
        reconcile_requested_ = true;
        if (full) reconcile_full_ = true;
        const auto not_before = std::chrono::steady_clock::now() + defer;
        if (not_before > reconcile_not_before_) reconcile_not_before_ = not_before;
    }
    reconcile_cv_.notify_one();
}

void ModelRegistry::reconcile_loop() {
    const auto every = std::chrono::minutes(std::max(0, cfg_.reconcile_minutes));
    for (;;) {
        bool on_request = false;
        bool full = true;
        {
            std::unique_lock<std::mutex> lk(reconcile_mu_);
            // With the timer disabled this still waits on the condvar, so an
            // overflow can request a sweep even when the periodic one is off.
            const auto pred = [this] { return reconcile_requested_ || stopping_.load(
                                           std::memory_order_acquire); };
            if (every.count() == 0) reconcile_cv_.wait(lk, pred);
            else                    reconcile_cv_.wait_for(lk, every, pred);
            if (stopping_.load(std::memory_order_acquire)) return;
            on_request = reconcile_requested_;
            if (on_request) {
                // Honour the deferral. Waiting on the condvar rather than
                // sleeping keeps shutdown prompt, and a later request that
                // pushes not_before further out is picked up because the
                // predicate re-reads it.
                reconcile_cv_.wait_until(lk, reconcile_not_before_, [this] {
                    return stopping_.load(std::memory_order_acquire) ||
                           std::chrono::steady_clock::now() >= reconcile_not_before_;
                });
                if (stopping_.load(std::memory_order_acquire)) return;
            }
            reconcile_requested_ = false;
            full = !on_request || reconcile_full_;
            reconcile_full_ = false;
        }
        // Never race the boot walk over the same files: it is already reading
        // the whole tree, and only_new would turn every one of our findings
        // into a no-op anyway. Pure wasted I/O on a box mid-scan.
        if (!discovery_done_.load(std::memory_order_acquire)) {
            // (a REQUEST is kept for when the walk is done: what asked for it is still to be looked at)
            if (on_request) request_reconcile(std::chrono::milliseconds(1000), full);
            continue;
        }
        if (stopping_.load(std::memory_order_acquire)) return;
        reconcile(!on_request ? "periodic" : full ? "requested" : "side units", full);
    }
}

// THE SAFETY NET UNDER INOTIFY.
//
// inotify is not a guarantee, and treating it as one cost us 1,318 LoRAs on
// maltose (2026-09-06): 35,796 files on disk, 34,478 advertised, 1,289 of the
// missing ones in a single directory. The kernel queue is bounded
// (max_queued_events, 16,384 by default) and a bulk copy of 35k files
// overruns it; every event past the limit is DROPPED and the only notice is a
// single IN_Q_OVERFLOW, which this daemon discarded because it carries no
// name. Files that exist on disk were then invisible for the life of the
// process, and a job asking for one got "unknown lora".
//
// There is no way to make inotify lossless, so the fix is not to depend on it
// being lossless: walk the tree and register whatever is missing. Runs on
// overflow, when a new directory appears, and on a timer.
std::size_t ModelRegistry::reconcile(const char* why, bool full) {
    const auto t0 = std::chrono::steady_clock::now();
    std::size_t before = 0;
    { std::shared_lock lock(mu_); before = by_path_.size(); }
    sweep_changed_.store(false, std::memory_order_release);

    for (const auto& root : cfg_.roots) {
        if (stopping_.load(std::memory_order_acquire)) break;
        if (!full && !side_role(root.role)) continue;
        try {
            scan_root(root, /*only_new=*/true);
        } catch (const std::exception& ex) {
            spdlog::error("registry: reconcile of {} aborted: {}", root.path.string(), ex.what());
        } catch (...) {
            spdlog::error("registry: reconcile of {} aborted on a non-std exception", root.path.string());
        }
    }

    // What this sweep listed or dropped without hashing anything reaches no hash drain: the gates and
    // the advertisement are refreshed here.
    // (gates first, then the push, as at the hash drain: a bot that reads the inventory reads the gates
    // of the same moment)
    if (sweep_changed_.exchange(false, std::memory_order_acq_rel)) {
        fire_inventory_settled();
        if (EventBus* bus = bus_.load(std::memory_order_acquire)) bus->publish(RegistryInventorySettled{"sweep"});
    }

    std::size_t after = 0;
    { std::shared_lock lock(mu_); after = by_path_.size(); }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    const std::size_t found = after > before ? after - before : 0;

    if (found) {
        // WARN, not info: every file here is one inotify lost, and it was
        // missing from the catalog until this moment. A burrow silently short
        // of the models it is supposed to have is exactly the failure this
        // exists to surface, so it must be greppable and must not read as
        // routine bookkeeping.
        // (Also the road by which a side root's new units arrive: those are found here by design.)
        spdlog::warn("registry: reconcile ({}) RECOVERED {} file(s) not known before (lost inotify events, "
                     "or new units of a side root) — now {} known, swept in {} ms", why, found, after, ms);
    } else {
        spdlog::info("registry: reconcile ({}) — {} known, nothing missing, {} ms",
                     why, after, ms);
    }
    return found;
}

bool ModelRegistry::under_side_root(const std::filesystem::path& file) const {
    // (the root itself counts: its own removal or return is an event on it)
    const std::string path = dir_prefix(file.lexically_normal());
    for (const auto& prefix : side_root_prefixes_)
        if (path.compare(0, prefix.size(), prefix) == 0) return true;
    return false;
}

void ModelRegistry::scan_root(const RegistryRoot& root, bool only_new) {
    if (side_role(root.role)) { scan_units(root, only_new); return; }
    ModelKind hint = ModelKind::Unknown;   // (a family root: each file is what its header says)
    if (root.role == RootRole::Checkpoints) hint = ModelKind::SDXLCheckpoint;
    if (root.role == RootRole::Loras) hint = ModelKind::LoRA;
    scan_directory(root.path, hint, only_new);
}

// The units of a side root. THE layout rules of each side kind, once: what the five caches each walked
// and resolved for themselves.
void ModelRegistry::scan_units(const RegistryRoot& root, bool only_new) {
    namespace fs = std::filesystem;
    std::error_code ec;
    // A root that is not there holds no units: an ordinary, empty walk (what it held is dropped below),
    // said once and once more when it is back. One that cannot be looked at proves nothing.
    const bool missing = root.role == RootRole::Files ? !fs::is_regular_file(root.path, ec)
                                                      : !fs::is_directory(root.path, ec);
    if (missing && ec && ec != std::errc::no_such_file_or_directory) {
        spdlog::error("registry: cannot look at {}: {}", root.path.string(), ec.message());
        return;
    }
    ec.clear();
    {
        std::lock_guard lock(missing_roots_mu_);
        if (missing && missing_roots_.insert(root.path.string()).second) {
            // (an embeddings directory is made when the first one is uploaded: no error that it is not)
            if (root.role == RootRole::Embeddings)
                spdlog::warn("registry: {} does not exist: no embeddings until it does", root.path.string());
            else if (root.role == RootRole::Files)
                spdlog::error("registry: a file the configuration names is not there (or is no file): {}",
                              root.path.string());
            else
                spdlog::error("registry: configured directory does not exist — everything under it is "
                              "missing: {}", root.path.string());
        } else if (!missing && missing_roots_.erase(root.path.string())) {
            spdlog::info("registry: {} is there now", root.path.string());
        }
    }
    struct Unit {
        fs::path weight;
        ModelKind kind;
        std::vector<Sidecar> sidecars;
    };
    std::map<std::string, Unit> units;   // by name
    if (!missing && root.role == RootRole::Files)
        units[root.path.stem().string()] = Unit{root.path, ModelKind::NamedFile, {}};
    const auto exists = [](const fs::path& p) { std::error_code e; return fs::is_regular_file(p, e); };
    const auto sidecar = [](const fs::path& p) { return Sidecar{p, std::nullopt, {}}; };
    // (the first .safetensors of a directory by name: a directory's own order is not one)
    const auto first_safetensors = [](const fs::path& dir) {
        fs::path best;
        std::error_code e;
        for (fs::directory_iterator it(dir, e), end; !e && it != end; it.increment(e)) {
            std::error_code fe;
            if (it->is_regular_file(fe) && it->path().extension() == ".safetensors" &&
                (best.empty() || it->path() < best))
                best = it->path();
        }
        return best;
    };
    // Embeddings: every .safetensors under the root, at any depth, small enough to be one (a dot-name
    // is a download still under way). Known by content, so a unit's name is only its place.
    if (!missing && root.role == RootRole::Embeddings) {
        for (fs::recursive_directory_iterator it(root.path, fs::directory_options::skip_permission_denied, ec), end;
             !ec && it != end; it.increment(ec)) {
            if (stopping_.load(std::memory_order_acquire)) return;
            const auto& p = it->path();
            std::error_code fe;
            // (the extension in any case, as these files were always found)
            const std::string ext = ascii_lower(p.extension().string());
            if (!it->is_regular_file(fe) || ext != ".safetensors") continue;
            if (p.filename().string().front() == '.') continue;
            const auto size = it->file_size(fe);
            if (fe || size > kMaxPromptEmbeddingBytes) continue;
            units[p.lexically_relative(root.path).replace_extension().string()] = Unit{p, ModelKind::Embedding, {}};
        }
    }
    for (fs::directory_iterator it = missing || root.role == RootRole::Embeddings || root.role == RootRole::Files
                                         ? fs::directory_iterator()
                                                                                 : fs::directory_iterator(root.path, ec),
                                end;
         !ec && it != end; it.increment(ec)) {
        if (stopping_.load(std::memory_order_acquire)) return;
        const auto& p = it->path();
        std::error_code fe;
        const bool is_dir = it->is_directory(fe);
        const bool is_file = !is_dir && it->is_regular_file(fe);
        const std::string ext = p.extension().string();
        switch (root.role) {
            case RootRole::Upscalers: {
                if (!is_file || (ext != ".pth" && ext != ".pt" && ext != ".safetensors")) break;
                // (one name in two formats: .pth, then .pt, then .safetensors, as a job resolved it)
                const auto rank = [](const std::string& e) { return e == ".pth" ? 0 : e == ".pt" ? 1 : 2; };
                const auto held = units.find(p.stem().string());
                if (held == units.end() || rank(ext) < rank(held->second.weight.extension().string()))
                    units[p.stem().string()] = Unit{p, ModelKind::Upscaler, {}};
                break;
            }
            case RootRole::Vaes:
                if (is_file && ext == ".safetensors") units[p.stem().string()] = Unit{p, ModelKind::StandaloneVAE, {}};
                break;
            case RootRole::Taggers:
                if (is_dir) {
                    // PILOT2: model.safetensors + tags.json. JTP-3: one .safetensors with its own metadata.
                    if (exists(p / "model.safetensors") && exists(p / "tags.json"))
                        units[p.filename().string()] = Unit{p / "model.safetensors", ModelKind::Tagger,
                                                            {sidecar(p / "tags.json")}};
                    else if (const auto one = first_safetensors(p); !one.empty())
                        units[p.filename().string()] = Unit{one, ModelKind::Tagger, {}};
                } else if (is_file && ext == ".safetensors" && exists(root.path / "tags.json") &&
                           !units.contains(p.stem().string())) {
                    // (the old single-tagger layout: <root>/<name>.safetensors beside <root>/tags.json)
                    units[p.stem().string()] = Unit{p, ModelKind::Tagger, {sidecar(root.path / "tags.json")}};
                }
                break;
            case RootRole::BgRemovers:
                if (is_dir && exists(p / "model.safetensors"))
                    units[p.filename().string()] = Unit{p / "model.safetensors", ModelKind::BgRemover, {}};
                break;
            case RootRole::Embedders: {
                if (!is_dir || !exists(p / "model.safetensors") || !cfg_.embedder_kind) break;
                const ModelKind kind = cfg_.embedder_kind(p);
                if (kind != ModelKind::VisionEmbedder && kind != ModelKind::TextEmbedder) break;
                Unit unit{p / "model.safetensors", kind, {}};
                // (what the loaders read beside the weights: the shape, and a text embedder's tokenizer)
                for (const char* name : {"config.json", "tokenizer.json"})
                    if (exists(p / name)) unit.sidecars.push_back(sidecar(p / name));
                units[p.filename().string()] = std::move(unit);
                break;
            }
            default: break;
        }
    }
    if (ec) spdlog::error("registry: walk of {} stopped early: {}", root.path.string(), ec.message());

    std::set<std::string> present;
    for (auto& [name, unit] : units) {
        present.insert(unit.weight.string());
        scan_file(root.path, false, unit.kind, only_new, unit.weight, name, std::move(unit.sidecars));
    }
    // A unit that is gone from the disk (or no longer a whole unit) is gone from the registry. Not when
    // the walk itself failed: an unreadable directory proves nothing absent.
    if (ec) return;
    // (a Files root is its one file: the range below is that path alone, as the configuration spells
    // it, which is its key)
    const std::string prefix = root.role == RootRole::Files ? root.path.string() : dir_prefix(root.path.lexically_normal());
    if (prefix.empty()) return;
    // Only what THIS root registers: its role's kinds, and nothing under another side root nested in it.
    const auto in_nested_root = [&](const std::string& path) {
        for (const auto& other : side_root_prefixes_)
            if (other.size() > prefix.size() && path.compare(0, other.size(), other) == 0) return true;
        return false;
    };
    std::vector<std::shared_ptr<ModelEntry>> gone;
    {
        std::unique_lock lock(mu_);
        for (auto it = side_units_.lower_bound(prefix);
             it != side_units_.end() &&
             (root.role == RootRole::Files ? it->first == prefix : it->first.compare(0, prefix.size(), prefix) == 0);) {
            const auto e = it->second;
            if (role_makes(root.role, e->kind) && !present.contains(it->first) && !in_nested_root(it->first)) {
                by_path_.erase(it->first);
                gone.push_back(e);
                it = side_units_.erase(it);
            } else {
                ++it;
            }
        }
    }
    // (embeddings are in no list the settle refreshes: their set is told by the event below)
    if (!gone.empty() && root.role != RootRole::Embeddings) sweep_changed_.store(true, std::memory_order_release);
    for (const auto& e : gone) {
        std::string_view word = "unit";
        for (const auto& [kind, token] : kKindTokens)
            if (kind == e->kind) word = token;
        spdlog::info("registry: {} '{}' is gone from {}", word, e->name, root.path.string());
        // (Its cache row goes with a file that is gone, not with a root that is: a mount that comes
        // back finds its rows and hashes nothing again.)
        // (Nor with a root found EMPTY, which is what a mount that went away leaves. A row left for a
        // file truly gone answers for no other file and goes at the cache's next load.)
        if (missing || units.empty()) continue;
        if (auto* cache = cache_for_dir(e->path.parent_path())) cache->erase_entry(e->path.filename().string());
    }
    // (whatever this walk listed from a cache row or dropped: the set is compared by who is told)
    if (root.role == RootRole::Embeddings)
        if (EventBus* bus = bus_.load(std::memory_order_acquire)) bus->publish(EmbeddingsChanged{});
}

void ModelRegistry::scan_directory(const std::filesystem::path& dir, ModelKind hint,
                                   bool only_new) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        // CONFIGURATION ERROR, not a passing note: every model that directory
        // was meant to provide is simply absent from the catalog, so jobs
        // naming one fail later with "model not found" — or, for a family whose
        // dir key is unset and falls back to a path that does not exist, die
        // deeper still at open(). Named as such so it is greppable.
        spdlog::error("registry: configured model directory does not exist, "
                      "SKIPPING it — every model under it will be missing from "
                      "the catalog: {}", dir.string());
        return;
    }

    // Explicit iteration with the NON-THROWING increment. A range-for over a
    // recursive_directory_iterator desugars to ++__begin, and that overload
    // throws -- passing an error_code to the CONSTRUCTOR only covers opening
    // the top directory, not the descent. Every subsequent step across live
    // storage (a subdirectory renamed by an rsync, a permission fixup, a
    // stalled mount) would throw from a background thread, which is
    // std::terminate. The increment(ec) form reports instead, so one bad
    // subtree costs that subtree and the walk carries on.
    std::filesystem::recursive_directory_iterator it(dir, ec), end;
    if (ec) {
        spdlog::error("registry: cannot walk {}: {}", dir.string(), ec.message());
        return;
    }
    // Classifier "10": is this scan root a MOSS directory (configured as [dirs]
    // moss, or named "moss" in any case)? Worked out once per walk; files below
    // it are checked by their own path (see the reuse rule).
    const bool root_is_moss = [&] {
        const auto root = dir.lexically_normal();
        for (const auto& m : moss_dirs_)
            if (std::filesystem::path(m).lexically_normal() == root) return true;
        // (a configured "/x/moss/" has an empty filename(): its last component)
        return is_moss_dir_name(root.has_filename() ? root.filename() : root.parent_path().filename());
    }();
    // (a whole-tree root that lies INSIDE a side root is that root's, said at construction: not walked)
    if (under_side_root(dir)) return;
    const bool nests_side_root = !side_root_prefixes_.empty();
    for (; it != end; it.increment(ec)) {
        if (ec) {                                 // ITERATOR error only
            spdlog::error("registry: walk of {} stopped early: {} — models past "
                          "this point are MISSING from the catalog",
                          dir.string(), ec.message());
            break;
        }
        // Shutdown must not wait for a 35,640-file tier to finish. The
        // destructor joins this thread, so without a cancellation point a
        // restart issued mid-walk blocks for the whole remaining walk --
        // forever, if the storage is stalled in a stat().
        if (stopping_.load(std::memory_order_acquire)) return;
        const auto& de = *it;
        std::error_code fec;                      // per-file stat ec: MUST NOT pollute the loop-top
        // A side root nested in this tree is its own root's: its units are not this walk's files.
        // (asked of directories only: a file under one is never reached once its directory is passed by)
        if (nests_side_root && de.is_directory(fec) && under_side_root(de.path())) {
            it.disable_recursion_pending();
            continue;
        }
        if (!de.is_regular_file(fec)) continue;   // break, or one unreadable file silently truncates
                                                  // the entire model walk (every later file skipped).
        if (de.path().extension() != ".safetensors") continue;
        scan_file(dir, root_is_moss, hint, only_new, de.path(), de.path().stem().string(), {});
    }
}

void ModelRegistry::scan_file(const std::filesystem::path& root_dir, bool root_is_moss, ModelKind hint,
                              bool only_new, const std::filesystem::path& file, std::string name,
                              std::vector<Sidecar> sidecars, const SafetensorsHashes* verified) {
    std::error_code fec;
    bool known_changed = false;

    if (only_new) {
        // Leave anything already known exactly as it is. Cheap enough to
        // run over 35,796 files -- one hash-map probe per path, no stat
        // and no fpcache read, so a sweep that finds nothing costs the
        // directory walk and nothing else.
        //
        // A FAILED entry is the exception: it is retried. Hashing can fail
        // because the file really is corrupt, or because it was caught
        // mid-copy, and a sweep that skipped Failed would make the second
        // case permanent -- the entry sits in by_path_ forever, so nothing
        // ever looks at the file again.
        //
        // Except a file whose own bytes proved it corrupt (truncated or
        // bad offsets) and which has not changed since: it fails
        // identically forever. Maltose re-hashed two truncated LoRAs (on
        // disk since 2025-07) every 30 minutes, and each failure drained
        // the hash queue into a full registry settle. An I/O or resource
        // failure records no defect and is still retried every sweep.
        // FileVersion carries size, mtime and ctime, so any write moves it.
        std::optional<FileVersion> parked;
        std::optional<ModelEntry> known_unit;
        {
            std::shared_lock lock(mu_);
            auto it2 = by_path_.find(file.string());
            if (it2 != by_path_.end()) {
                if (it2->second->status != HashStatus::Failed) {
                    // A side unit whose files changed is registered again (its sweep is how a change
                    // to it is seen at all); every other known file is left as it is.
                    if (!side_kind(hint) || !side_kind(it2->second->kind)) return;
                    known_unit = *it2->second;   // (its files are stat'ed below, outside the lock)
                } else {
                    parked = it2->second->defect_version;
                }
            }
        }
        if (known_unit) {
            if (!unit_changed(*known_unit, sidecars)) return;
            known_changed = true;
        }
        if (parked && FileVersion::read(file) == parked) {
            spdlog::debug("registry: '{}' is corrupt and unchanged since it failed — not re-hashing",
                          file.string());
            return;
        }
    }
    // (a side unit's at the start's walk too: it has no watcher that would hold it until it settles)
    if (only_new || side_kind(hint)) {
        // SETTLE GATE. The inotify path holds a newly-seen file until its
        // size has been stable for 2 s, because hashing a file that is
        // still being written produces a hash of a PARTIAL file -- and
        // that entry then goes Ready and is never revisited, so the wrong
        // content hash is served for the life of the process. The sweep
        // reached the same files by a different road and had no such
        // guard; worse, the overflow trigger fires DURING a bulk copy, so
        // it is the path most likely to meet a half-written file.
        //
        // mtime age is the test: a file being written has its mtime
        // bumped continuously, so it stays inside the window for as long
        // as the copy runs and only ages out once the writer stops. A
        // file skipped here is not lost -- the next sweep takes it.
        const auto mt = static_cast<std::uint64_t>(
            std::max<std::int64_t>(0, file_mtime_ns(file)));
        const auto now_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        constexpr std::uint64_t kSettleNs = 5ull * 1000 * 1000 * 1000;
        if (mt != 0 && now_ns > mt && now_ns - mt < kSettleNs) {
            spdlog::debug("registry: '{}' modified {:.1f}s ago — still settling, "
                          "leaving it for the next sweep",
                          file.string(), (now_ns - mt) / 1e9);
            // (a side unit has no watcher holding it until it settles: its next sweep is asked for here)
            if (side_kind(hint))
                request_reconcile(std::chrono::milliseconds((kSettleNs - (now_ns - mt)) / 1000000 + 500),
                                  /*full=*/false);
            return;
        }
    }

    // ONE LINE PER FILE, NEVER AGGREGATED.
    //
    // The walk itself was completely dark: maltose spent 970 SECONDS here
    // across 6,066 files and emitted a single summary at the end, so there
    // was no way to see which files or which directory cost the time. On a
    // 16M-recordsize dataset with primarycache=metadata every stat and
    // every .fpcache read pulls a full record off the pool, which is how
    // ~200 MiB of useful data cost 300 GiB of block reads. A per-file line
    // is the only thing that makes that attributable.
    const auto t_file0 = std::chrono::steady_clock::now();

    const auto ns = admitted_namespace(file);
    if (!ns) return;

    // Per-subdirectory fpcache: each containing directory gets its own
    // .fpcache file so categories stay independent at 200k+ entries.
    auto* cache = cache_for_dir(file.parent_path());

    auto e = std::make_shared<ModelEntry>();
    e->path = file;
    e->ns = *ns;
    e->name = std::move(name);
    e->size_bytes = std::filesystem::file_size(file, fec);
    if (fec) return;   // vanished / unstat-able mid-scan: skip, don't record size (uintmax_t)-1
    e->mtime_ns = file_mtime_ns(file);
    e->file_version = FileVersion::read(file);
    if (!e->file_version) return;
    e->kind = hint;  // refined after header inspection (a side unit's stays: it is its root's role)
    e->sidecars = std::move(sidecars);
    for (auto& sidecar : e->sidecars) sidecar.version = FileVersion::read(sidecar.path);

    // Schema v3 binds cached full hashes to a replacement/write-aware
    // version. Legacy size/mtime-only rows need one full verification.
    bool cached_ready = false;
    if (cache) {
        const std::string fname = file.filename().string();
        auto row = cache->get(fname);
        const bool size_mtime_match =
            row && row->size == e->size_bytes && row->mtime_ns == e->mtime_ns;
        auto vit = row ? row->extras.find("v") : decltype(row->extras.find("v")){};
        const auto fvit = row ? row->extras.find("file_version") : decltype(row->extras.find("file_version")){};
        const bool stamp_match = row && fvit != row->extras.end() &&
            stamp_without_device(fvit->second) == stamp_without_device(e->file_version->token());
        const bool schema_ok = row && vit != row->extras.end() && vit->second == "3" && stamp_match;

        // MIGRATE v2 ROWS, DO NOT DISCARD THEM.
        //
        // v3 binds a cached digest to the file version (inode, size, mtime
        // AND ctime; the device is stored but not compared, see
        // stamp_without_device), which is a genuine strengthening: it
        // closes inode reuse, where a different file lands at the same path
        // with a coincidentally identical size and mtime. But rejecting
        // every v2 row costs a full re-hash of the entire library on the
        // next start of every burrow -- 35,890 files and about two hours on
        // maltose alone -- to re-derive digests the daemon already has.
        //
        // A v2 row that still matches size and mtime is exactly as
        // trustworthy as it was yesterday: size+mtime IS the test this
        // daemon shipped with for its whole history, and nothing about the
        // bytes changed when the schema did. So accept it once, stamp the
        // current file_version onto it, and every read after this one gets
        // the stronger v3 guarantee. The upgrade is a single appended line
        // per file, written below only on a genuine hit.
        const bool legacy_v2 = row && vit != row->extras.end() && vit->second == "2" &&
                               !row->extras.contains("file_version");
        const bool migrate = legacy_v2 && size_mtime_match && !row->sha256.empty();

        if (size_mtime_match && (schema_ok || migrate) && !row->sha256.empty()) {
            // A complete digest at this exact file version is reusable.
            e->sha256 = row->sha256;
            auto sd = row->extras.find("sha256_data");
            if (sd != row->extras.end()) e->sha256_data = sd->second;

            // Classification (kind + lora_arch), on the other hand, is only reused if it was
            // produced by the CURRENT classifier. A stale "cv" means the classify() logic has
            // changed since this entry was cached; leave cached_ready false so the entry falls
            // through to process_entry, which -- seeing e->sha256 already set -- re-reads just
            // the header and re-classifies WITHOUT re-hashing the file.
            auto cvit = row->extras.find("cv");
            const auto kind = row->extras.find("kind");
            const auto parsed_kind = kind == row->extras.end()
                ? std::optional<ModelKind>{} : cached_kind(kind->second);
            // Whether the row stands, its header unread, is the revision table's answer
            // (kClassifierRevisionChanges): on a library host a change that touches a few
            // hundred files must not read 37,000 headers.
            CachedRowFacts facts;
            if (cvit != row->extras.end())
                std::from_chars(cvit->second.data(), cvit->second.data() + cvit->second.size(), facts.revision);
            const auto cached_arch = row->extras.find("lora_arch");
            const auto arch_is = [&](ModelFamily family) {
                return cached_arch != row->extras.end() && cached_arch->second == family_to_string(family);
            };
            facts.unknown = parsed_kind && *parsed_kind == ModelKind::Unknown;
            facts.lora = parsed_kind && *parsed_kind == ModelKind::LoRA;
            facts.lora_anima = facts.lora && arch_is(ModelFamily::Anima);
            facts.lora_zimage = facts.lora && arch_is(ModelFamily::ZImage);
            facts.moss_dit = parsed_kind && *parsed_kind == ModelKind::MossDiT;
            // (a directory named "moss", any case, at or below the scan root, never above it)
            facts.under_moss_dir = root_is_moss;
            if (!facts.under_moss_dir)
                for (const auto& part : file.lexically_relative(root_dir).parent_path())
                    if (is_moss_dir_name(part)) { facts.under_moss_dir = true; break; }
            const int row_revision = facts.revision;
            const bool classifier_current = classification_stands(facts);
            if (const auto lu = row->extras.find("lu"); lu != row->extras.end())
                std::from_chars(lu->second.data(), lu->second.data() + lu->second.size(), e->last_use_day);

            // A v3 row is complete by construction: the new writer stores
            // every flag explicitly, so a missing one means a damaged row.
            // A MIGRATED v2 row was written by the old writer, which only
            // stored v_pred/ztsnr when true and metadata when non-empty --
            // on maltose not one of 35,858 rows carries v_pred or ztsnr,
            // and 250 lack metadata. Demanding them sent every migrated
            // file back through a header read: no full hash, but on a
            // 16 MiB-recordsize dataset with primarycache=metadata each
            // header read pulls a full record, which is the 970-second
            // startup class this whole effort exists to prevent. Absent
            // means false/empty for a legacy row, exactly as the old
            // reader took it.
            const bool flags_complete = migrate ||
                (row->extras.contains("v_pred") && row->extras.contains("ztsnr"));
            // An Unknown row must carry the reason its warning prints; one
            // without it is re-classified from the header, once.
            const bool reason_complete = !parsed_kind || *parsed_kind != ModelKind::Unknown ||
                                         row->extras.contains("why");
            // A complete row is restored: Ready and advertised when this
            // classifier's rules let it stand, else Rereading, its hash kept
            // and its header queued to be read by this classifier. A
            // Rereading file is NOT on any list and owns no name until it is
            // read (owner 12-18: a file that is not hashed and ready does not
            // exist; the burrow serves what it has meanwhile, and the files
            // rejoin one by one).
            if (cvit != row->extras.end() && parsed_kind && reason_complete &&
                row->extras.contains("lora_arch") && flags_complete) {
                const auto flag = [&](const char* k) {
                    const auto it2 = row->extras.find(k);
                    return it2 != row->extras.end() && it2->second == "1";
                };
                e->kind = *parsed_kind;
                e->sdxl_v_pred = flag("v_pred");
                e->sdxl_ztsnr = flag("ztsnr");
                e->lora_arch = arch_from_cache(row->extras.at("lora_arch"));
                // (a MOSS DiT's row carries its baked step count; one without it is read again)
                bool steps_known = e->kind != ModelKind::MossDiT;
                e->moss_steps = 0;
                if (const auto ms = row->extras.find("moss_steps"); !steps_known && ms != row->extras.end()) {
                    const auto* end = ms->second.data() + ms->second.size();
                    steps_known = std::from_chars(ms->second.data(), end, e->moss_steps).ptr == end &&
                                  e->moss_steps >= 0 && e->moss_steps <= 64;
                }
                const bool stands = classifier_current && steps_known;
                // (a row that stands unread is, by the rule that lets it stand,
                // what this build would make of it)
                // (one read again for its steps alone must stay a row that is read again, whoever
                // rewrites it meanwhile: a move, a rename)
                e->classification_revision = stands ? kClassifierRevision
                                           : steps_known ? row_revision
                                           : std::min(row_revision, kClassifierRevision - 1);
                e->status = stands ? HashStatus::Ready : HashStatus::Rereading;
                cached_ready = true;
                // Same silent drop as a fresh Unknown, replayed from cache on
                // every warm start -- so it is said on every warm start too,
                // with the reason process_entry stored in the row.
                if (e->kind == ModelKind::Unknown) {
                    const auto why = row->extras.find("why");
                    spdlog::warn("registry: {} is cached as unknown and will NOT be advertised: {}",
                                 file.string(), why != row->extras.end() ? why->second
                                     : std::string("reason not recorded"));
                }
                // Stamp the v2 upgrade. ONLY on this branch: when the entry
                // is not fully cached it goes on to process_entry, which
                // writes a complete v3 row itself, and writing here too
                // would append a second line for the same file.
                // superseding_row keeps the row's payload digests and an
                // Unknown's reason, which a bare fingerprint_row dropped.
                if (migrate)
                    cache->put_keeping(superseding_row(*e, row), kContentExtraPrefix);
                // ANNOUNCE IT NOW. A cache hit is Ready the instant it is
                // scanned, but only process_entry ever published
                // ModelReady, so a connected bot learned nothing about a
                // 35,000-file tier until the whole walk finished. The WS
                // coalescer turns these into large inventory_delta
                // blocks as the walk proceeds (owner: "start sending the
                // inventory as it finds it, in large blocks").
                // (a row waiting to be read again is not ready: said when it has been)
                // (nor a side unit: no list a client is sent holds one by this event)
                if (EventBus* bus = bus_.load(std::memory_order_acquire);
                    bus && e->status == HashStatus::Ready && !side_kind(hint))
                    bus->publish(ModelReady{e->name, file.string(), e->ns});
            }
            // else: e->sha256 is set (re-hash skipped) but cached_ready stays false → the entry
            // is queued for process_entry, which re-classifies from the header only.
        }
    }

    // (a file this burrow wrote: the hashes it computed over these bytes, and the caller reads it now)
    bool adopted = false;
    if (verified && !cached_ready && e->file_version && same_written_bytes(*e->file_version, verified->file_version) &&
        !verified->sha256_full.empty()) {
        e->sha256 = verified->sha256_full;
        e->sha256_data = verified->sha256_data;
        adopted = true;
    }

    if (side_kind(hint)) {
        // The kind is the root's role, whatever a row says; and the row's sidecars must be THESE files
        // as they are now, or the unit goes to a hasher (which hashes only what has no hash).
        e->kind = hint;
        const auto row = cache ? cache->get(file.filename().string()) : std::optional<FpRow>{};
        const auto sc = row ? row->extras.find("sc") : decltype(row->extras.find("sc")){};
        const auto cached = row && sc != row->extras.end() ? sidecars_from_cache(sc->second)
                                                          : std::map<std::string, std::pair<std::string, std::string>>{};
        for (auto& sidecar : e->sidecars) {
            const auto hit = cached.find(sidecar.path.filename().string());
            if (hit != cached.end() && sidecar.version &&
                hit->second.first == stamp_without_device(sidecar.version->token())) {
                sidecar.sha256 = hit->second.second;
            } else if (cached_ready) {
                cached_ready = false;
                e->status = HashStatus::Pending;
            }
        }
    }

    {
        const double file_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_file0).count();
        spdlog::info("[scan] {} {:.2f} MiB in {:.1f} ms ({})",
                     file.string(),
                     e->size_bytes / (1024.0 * 1024.0), file_ms,
                     cached_ready ? "fpcache hit" : "queued for hash");
    }

    // Register in maps.
    bool name_taken = false;
    bool queue_it = false;   // (decided under the lock: the entry is another thread's too once registered)
    std::vector<ModelReady> promoted;
    {
        std::unique_lock lock(mu_);
        // Another discovery path may have published while this scan read
        // its cache row. Preserve that live owner; retire only a Failed
        // entry being retried by this scan.
        if (const auto prior = by_path_.find(file.string()); prior != by_path_.end()) {
            const auto retired = prior->second;
            if (retired->status != HashStatus::Failed && !known_changed) return;
            withdraw_name_locked(true, name_key(*retired), retired, promoted);
            withdraw_name_locked(false, name_key(*retired), retired, promoted);
            erase_index_if(by_sha256_, hash_key(*retired, retired->sha256), retired);
            erase_index_if(by_sha256_data_, hash_key(*retired, retired->sha256_data), retired);
        }
        if (FileVersion::read(file) != e->file_version) {
            cached_ready = false;
            e->sha256.clear();
            e->sha256_data.clear();
            e->status = HashStatus::Pending;
        }
        by_path_[file.string()] = e;
        if (side_kind(e->kind)) side_units_[file.string()] = e;
        if (cached_ready && e->status == HashStatus::Ready && e->kind != ModelKind::Embedding)
            sweep_changed_.store(true, std::memory_order_release);
        // A cache-restored Ready entry never passes through process_entry,
        // which is where the hash maps were filled -- so after a warm
        // restart find_by_hash() missed every model. Fill them here too.
        // (Not a side unit: it is asked for by name, and its bytes may be a family part's too.)
        if (cached_ready && e->status == HashStatus::Ready && !side_kind(e->kind)) {
            if (!e->sha256.empty())      by_sha256_[hash_key(*e, e->sha256)] = e;
            if (!e->sha256_data.empty()) by_sha256_data_[hash_key(*e, e->sha256_data)] = e;
        }
        name_taken = !publish_name_locked(e, promoted);
        queue_it = (!cached_ready || e->status == HashStatus::Rereading) && !(adopted && e->status == HashStatus::Pending);
        // Unknown / ZImageVAE / ZImageTextEncoder kinds wait for the hasher
        // to classify; they go into by_path_ but aren't user-selectable by
        // short-name. The pipeline pulls them via first_ready(kind).
    }
    publish_name_promotions(promoted);
    if (name_taken)
        spdlog::warn("registry: {} registered by path; another model owns its name",
                     file.string());

    if (queue_it) {
        {
            std::shared_lock rl(mu_);
            std::lock_guard ql(q_mu_);
            enqueue_locked(e, /*reread=*/e->status == HashStatus::Rereading);
        }
        q_cv_.notify_one();
        note_hash_enqueued();
    }
}

void ModelRegistry::enqueue_locked(const std::shared_ptr<ModelEntry>& e, bool reread) {
    if (reread) {
        reread_.emplace(std::pair{-e->last_use_day, e->path.string()}, e);
        return;
    }
    fresh_.push_back(e);
    fresh_pending_.fetch_add(1, std::memory_order_acq_rel);
}

void ModelRegistry::note_used(const std::vector<std::filesystem::path>& files) {
    const auto today = static_cast<std::int32_t>(
        std::chrono::floor<std::chrono::days>(std::chrono::system_clock::now()).time_since_epoch().count());
    bool any = false;
    {
        std::lock_guard lk(use_mu_);
        for (const auto& file : files) {
            auto& noted = use_noted_[file.string()];
            if (noted == today) continue;
            noted = today;
            use_unwritten_.emplace_back(file, today);
            any = true;
        }
    }
    if (!any) return;
    { std::lock_guard ql(q_mu_); use_pending_ = true; }
    q_cv_.notify_one();
}

void ModelRegistry::write_last_use() {
    std::vector<std::pair<std::filesystem::path, std::int32_t>> batch;
    {
        std::lock_guard lk(use_mu_);
        batch.swap(use_unwritten_);
    }
    for (const auto& [file, day] : batch) {
        {
            std::unique_lock lock(mu_);
            const auto live = by_path_.find(file.string());
            // (a file gone or replaced since has no row of these bytes to mark)
            if (live == by_path_.end() || live->second->status != HashStatus::Ready) {
                // (not marked: the next job that uses the file today notes it again)
                std::lock_guard lk(use_mu_);
                use_noted_.erase(file.string());
                continue;
            }
            live->second->last_use_day = std::max(live->second->last_use_day, day);
        }
        set_file_extra(file, "lu", std::to_string(day));
    }
}

void ModelRegistry::hasher_loop() {
    while (true) {
        std::shared_ptr<ModelEntry> e;
        bool stale = false;        // one to be read again, not one to be hashed
        bool write_uses = false;
        {
            std::unique_lock lock(q_mu_);
            q_cv_.wait(lock, [&]{ return stopping_ || use_pending_ || !queues_empty_locked(); });
            // Stop with work still queued. Waiting for an empty queue made
            // shutdown hash the whole backlog first — a re-hash of the LoRA
            // tier is hours of work, so systemd killed the daemon at its stop
            // timeout instead. Whatever is dropped here (from the walk, the
            // watcher, a rename or a retry) has no row at its current
            // version, so the next start's walk queues it again. A file a
            // hasher is already in is abandoned within one 8 MiB read of
            // its full hash (process_entry) and left Hashing, unwritten, to
            // the same next walk.
            if (stopping_) return;
            write_uses = std::exchange(use_pending_, false);
            if (!prioritized_.empty()) {
                e = std::move(prioritized_.front().entry);
                stale = !prioritized_.front().fresh;
                prioritized_.pop_front();
            } else if (!reread_.empty()) {
                e = std::move(reread_.begin()->second);
                stale = true;
                reread_.erase(reread_.begin());
            } else if (!fresh_.empty()) {
                e = std::move(fresh_.front());
                fresh_.pop_front();
            }
        }
        if (write_uses) {
            try {
                write_last_use();
            } catch (const std::exception& ex) {
                spdlog::error("model-registry: writing last-use days threw ({}); the order of a later re-read "
                              "is all that is lost", ex.what());
            }
        }
        if (!e) continue;   // (woken only to write them)
        // EXCEPTION NET. hasher_loop is a raw std::thread entry point, so any
        // escaping exception goes straight to std::terminate and kills the
        // ENTIRE daemon along with every in-flight GPU job — observed for real
        // when a .safetensors with a non-UTF-8 filename appeared in the loras
        // dir and FpCache's json dump threw type_error.316. The individual
        // throw sites get fixed as they are found, but a file dropped into a
        // watched directory is untrusted input arriving on a background
        // thread: one poisonous file must cost us that file, never the
        // process. Swallow, log, and keep draining the queue.
        std::string ename = "<null>";
        try {
            { std::shared_lock lock(mu_); ename = e->name; }
            process_entry(std::move(e));
        } catch (const std::exception& ex) {
            spdlog::error("model-registry: hashing '{}' threw ({}) — skipping "
                          "this file; the catalog continues", ename, ex.what());
        } catch (...) {
            spdlog::error("model-registry: hashing '{}' threw a non-standard "
                          "exception — skipping this file", ename);
        }
        // Count the file as done (whether it hashed cleanly or failed — either
        // way it left the queue) and tick the progress reporter.
        hash_done_.fetch_add(1, std::memory_order_relaxed);
        if (!stale) fresh_pending_.fetch_sub(1, std::memory_order_acq_rel);
        // A backlog still waits: the gates are settled again on the clock (kBacklogSettleMs), never per
        // file. (The drain itself settles them, and sends the full inventory, in report_hash_progress.)
        if (hash_done_.load(std::memory_order_relaxed) < hash_total_.load(std::memory_order_relaxed)) {
            const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            auto last = backlog_settled_ms_.load(std::memory_order_relaxed);
            if (now_ms - last >= kBacklogSettleMs &&
                backlog_settled_ms_.compare_exchange_strong(last, now_ms, std::memory_order_relaxed))
                fire_inventory_settled();
        }
        report_hash_progress();
    }
}

void ModelRegistry::note_hash_enqueued() {
    const std::uint64_t total = hash_total_.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::uint64_t done  = hash_done_.load(std::memory_order_relaxed);
    // A backlog bigger than a handful of files → bulk run; quiet the per-file
    // lines so the periodic progress line is the only info-level output.
    if (total - done > kBulkThreshold)
        hash_bulk_mode_.store(true, std::memory_order_relaxed);

    std::lock_guard lk(progress_mu_);
    if (!prog_running_) {
        prog_running_    = true;
        prog_ticked_     = false;
        prog_base_total_ = total - 1;  // everything enqueued before this batch
        prog_base_done_  = done;
        prog_last_done_  = done;
        prog_rate_       = 0.0;
        prog_start_      = prog_last_ = std::chrono::steady_clock::now();
    }
}

void ModelRegistry::report_hash_progress() {
    using namespace std::chrono;
    // Set when this call closes the batch, i.e. the hash queue just drained and
    // the catalog is settled. The callback runs AFTER progress_mu_ is dropped —
    // it re-expands the per-GPU model gates, which takes other locks, and doing
    // that under the progress mutex would invert the lock order against any
    // hasher that ticks progress from inside them.
    bool settled = false;
    {
    std::lock_guard lk(progress_mu_);
    if (!prog_running_) return;  // no batch open (shouldn't happen on completion)

    const auto now = steady_clock::now();
    const std::uint64_t total = hash_total_.load(std::memory_order_relaxed);
    const std::uint64_t done  = hash_done_.load(std::memory_order_relaxed);
    const bool drained = done >= total;

    const double since = duration<double>(now - prog_last_).count();
    if (!drained && since < kProgressIntervalS) return;

    // Smooth the rate over the window since the last line (EMA, recent-weighted)
    // so the ETA doesn't whipsaw as individual files of varying size complete.
    const double dt   = std::max(since, 1e-3);
    const double inst = static_cast<double>(done - prog_last_done_) / dt;  // files/sec
    prog_rate_     = prog_rate_ <= 0.0 ? inst : 0.5 * prog_rate_ + 0.5 * inst;
    prog_last_     = now;
    prog_last_done_ = done;

    // Batch-relative counts.
    const std::uint64_t b_total = total - prog_base_total_;
    const std::uint64_t b_done  = done  - prog_base_done_;

    if (!drained) {
        if (hash_bulk_mode_.load(std::memory_order_relaxed)) {
            const double frac = b_total ? static_cast<double>(b_done) / b_total : 0.0;
            const double eta  = prog_rate_ > 1e-6
                ? static_cast<double>(b_total - b_done) / prog_rate_ : -1.0;
            spdlog::info("registry: hashing {}  {} / {}  ({:.0f}%)  ·  {}  ·  ETA {}",
                         progress_bar(frac), commafy(b_done), commafy(b_total),
                         frac * 100.0, fmt_rate(prog_rate_ * 60.0), human_dur(eta));
            prog_ticked_ = true;
        }
    } else {
        if (prog_ticked_) {  // only summarise runs that actually showed progress
            const double elapsed = duration<double>(now - prog_start_).count();
            const double avg_min = elapsed > 0 ? static_cast<double>(b_done) / elapsed * 60.0 : 0.0;
            spdlog::info("registry: hashing complete  ·  {} file(s) in {}  ·  {} avg",
                         commafy(b_done), human_dur(elapsed), fmt_rate(avg_min));
        }
        prog_running_ = false;
        hash_bulk_mode_.store(false, std::memory_order_relaxed);
        // (taken with the run's end, under its lock: the next run's files set it for their own drain)
        settled = drain_changes_lists_.exchange(false, std::memory_order_acq_rel);
    }
    }   // progress_mu_ released

    if (settled) {
        // GATES FIRST, THEN THE PUSH. fire_inventory_settled runs the model
        // gate recompute synchronously on this thread; the bus publish only
        // enqueues for the WS thread, and that thread reads each card's
        // capabilities when it assembles the inventory head. Published
        // first, the push raced the recompute and could carry the pre-settle
        // capability set to every bot -- for a burrow with no H3 weights,
        // an "h3" it was about to lose, kept by the bot for the session.
        fire_inventory_settled();
        // A bulk hashing/reclassification pass just drained: everything it
        // touched is Ready now. One full snapshot to every bot beats the
        // thousands of per-model deltas they were assembling it from.
        if (EventBus* bus = bus_.load(std::memory_order_acquire))
            bus->publish(RegistryInventorySettled{"hashing"});
    }
}

void ModelRegistry::set_on_inventory_settled(std::function<void(InventoryChange)> cb) {
    {
        std::lock_guard lk(settled_mu_);
        on_inventory_settled_ = std::move(cb);
    }
    // The walk runs on its own thread from the constructor, and main registers
    // this callback after constructing the Dispatcher. A warm walk over a
    // small tree finishes in well under a second, so it can settle BEFORE the
    // callback exists -- and then no settle is ever delivered to it. Deliver
    // the one that already happened. (Outside the lock: fire takes it.)
    if (discovery_complete()) fire_inventory_settled();
}

void ModelRegistry::fire_inventory_settled(InventoryChange cause) {
    // settled_mu_ is HELD ACROSS cb(), deliberately.
    //
    // Copying the callback and dropping the lock let set_on_inventory_settled(nullptr)
    // return while a hasher was already running the copy. ~Dispatcher clears the
    // callback for exactly that reason — but members destroy in reverse
    // declaration order, and workers_ is declared after registry_, so workers_
    // is gone before ~ModelRegistry joins the hasher and watcher threads. The
    // callback iterates workers_ and locks each w->gpu_mu, and it first walks
    // the vlm/vaes directories (real IO), so the overlap is wide rather than
    // razor-thin.
    //
    // Holding the lock makes the clear synchronous with any in-flight
    // invocation: set_on_inventory_settled(nullptr) blocks until the callback
    // returns, and afterwards no new one can start. The only cost is that two
    // settle events serialise, which is correct anyway — they re-expand the same
    // gates. progress_mu_ is already released before we get here, so the
    // documented lock ordering is unchanged.
    std::lock_guard lk(settled_mu_);
    const auto& cb = on_inventory_settled_;
    if (!cb) return;
    // Runs on a hasher or the inotify watcher thread. A throw here would escape
    // into that loop and kill the worker for the rest of the process, taking
    // hashing or live model discovery with it.
    try {
        cb(cause);
    } catch (const std::exception& ex) {
        spdlog::error("registry: inventory-settled callback threw ({}) — "
                      "model gates may be stale until the next change", ex.what());
    } catch (...) {
        spdlog::error("registry: inventory-settled callback threw a non-standard "
                      "exception — model gates may be stale until the next change");
    }
}

void ModelRegistry::process_entry(std::shared_ptr<ModelEntry> e) {
    if (!e) return;
    ModelEntry work;
    // TWO kinds of work come off the queue, through this one function:
    //   * a file not hashed yet (Pending): it goes Hashing, is hashed, classified, and becomes Ready;
    //   * a REREAD (Rereading): hashed, its classification an older classifier's. It stays Rereading
    //     (on no list, owning no name) while its header is read; everything else below is the same code.
    // `in_flight` is the status the entry has while this worker owns it.
    bool reread = false;
    HashStatus in_flight = HashStatus::Hashing;
    {
        std::unique_lock lock(mu_);
        const auto live = by_path_.find(e->path.string());
        if (live == by_path_.end() || live->second != e) return;
        reread = e->status == HashStatus::Rereading;
        if (e->status != HashStatus::Pending && !reread) return;
        work = *e;  // immutable inputs for every unlocked read and diagnostic
        work.hash_attempt = ++e->hash_attempt;
        if (reread) in_flight = HashStatus::Rereading;
        else e->status = HashStatus::Hashing;
    }
    const Classification before_reread = work;

    // Set only by failures the file's own bytes prove (a parsed header whose
    // offsets are invalid or run past the end). I/O and resource failures
    // leave it empty, so the sweep keeps retrying those.
    std::optional<FileVersion> content_defect;

    // A move of in-flight work changes its captured location. Retry using a
    // new snapshot; a removed/replaced entry cannot publish into its successor.
    auto fail_or_retry = [&] {
        bool retry = false;
        Departure departure;
        {
            std::unique_lock lock(mu_);
            const auto live = by_path_.find(e->path.string());
            if (live != by_path_.end() && live->second == e &&
                e->hash_attempt == work.hash_attempt && e->status == in_flight) {
                // (A reread that could not READ the file fails as any file does: an I/O failure
                //  records no defect, so the next sweep retires the entry and finds the file
                //  again, by its cache row, as one to read again.)
                retry = e->path != work.path && !stopping_.load();
                if (retry) {
                    // (a moved file is hashed at its new place like a new one,
                    // and is not advertised by its old classification meanwhile)
                    std::lock_guard qlock(q_mu_);
                    enqueue_locked(e, /*reread=*/false);
                    ++e->hash_attempt;
                    e->status = HashStatus::Pending;
                } else {
                    fail_entry_locked(e, content_defect, departure);
                }
            }
        }
        if (retry) { note_hash_enqueued(); q_cv_.notify_one(); }
        publish_departure(departure);
    };

    bool published = false;
    bool name_taken = false;
    std::vector<ModelReady> promoted;
    try {
        const auto before = FileVersion::read(work.path);
        if (!before) throw std::runtime_error("source is missing or unreadable");
        // (a Pending entry holds a hash only by adoption, of bytes this burrow wrote: a link or a rename
        // since moves only the change time, and the bytes are the ones it hashed)
        const bool adopted_bytes = !reread && !work.sha256.empty() && work.file_version &&
                                   same_written_bytes(*before, *work.file_version);
        if (work.file_version != before && !adopted_bytes) {
            if (reread) {
                // Not the bytes the cached hash is of: no longer a reread. The
                // file is hashed like a new one.
                bool requeued = false;
                {
                    std::unique_lock lock(mu_);
                    const auto live = by_path_.find(e->path.string());
                    if (live != by_path_.end() && live->second == e &&
                        e->hash_attempt == work.hash_attempt && e->status == HashStatus::Rereading) {
                        // (it owned no name and no hash index while it waited)
                        e->sha256.clear();
                        e->sha256_data.clear();
                        e->status = HashStatus::Pending;
                        ++e->hash_attempt;
                        std::lock_guard qlock(q_mu_);
                        enqueue_locked(e, /*reread=*/false);
                        requeued = true;
                    }
                }
                if (requeued) {
                    note_hash_enqueued();
                    q_cv_.notify_one();
                }
                return;
            }
            work.sha256.clear();
            work.sha256_data.clear();
        }
        work.file_version = before;
        work.size_bytes = static_cast<std::uintmax_t>(before->size);
        work.mtime_ns = file_mtime_ns(work.path);

        // A side unit's kind is its root's role and is not asked of a header; a .pth or .pt weight file
        // has no header at all. A .safetensors one has its header checked like any file's.
        const bool side = side_kind(work.kind);
        const bool headerless = side && work.path.extension() != ".safetensors";
        std::uint64_t header_bytes = 0;
        bool unread = false;
        const auto header = headerless ? nlohmann::json::object()
                                       : read_safetensors_header(work.path, header_bytes, *before, &unread);
        if (header.empty() && !headerless) {
            // (a file whose own bytes are no safetensors file is left alone until they change, not read
            // again at every sweep: a Failed entry with no defect means the READING failed, and only
            // that is tried again.)
            if (!unread) content_defect = before;
            throw std::runtime_error("invalid safetensors metadata");
        }
        if (header_bytes > work.size_bytes)
            throw std::runtime_error("source changed while reading metadata");
        const auto data_bytes = work.size_bytes - header_bytes;
        for (auto it = header.begin(); it != header.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const auto offsets = it.value().find("data_offsets");
            if (offsets == it.value().end() || !offsets->is_array() || offsets->size() != 2 ||
                !(*offsets)[0].is_number_unsigned() || !(*offsets)[1].is_number_unsigned()) {
                content_defect = before;
                throw std::runtime_error("invalid tensor offsets: " + it.key());
            }
            const auto start = (*offsets)[0].get<std::uint64_t>();
            const auto end = (*offsets)[1].get<std::uint64_t>();
            if (start > end || end > data_bytes) {
                content_defect = before;
                throw std::runtime_error("tensor data is truncated: " + it.key());
            }
        }

        // An embedding is one only if a prompt can use it (the file's own bytes say).
        if (work.kind == ModelKind::Embedding) {
            try {
                check_prompt_embedding(work.path);
            } catch (const NotAPromptEmbedding&) {
                content_defect = before;   // (its bytes say so; a read that failed is tried again)
                throw;
            }
        }
        work.classification_revision = kClassifierRevision;
        std::string unknown_reason;
        if (!side) {
            work.kind = ModelKind::Unknown;
            work.sdxl_v_pred = false;
            work.sdxl_ztsnr = false;
            work.lora_arch.reset();
            work.moss_steps = 0;
            classify(header, work, unknown_reason);
            // A MOSS DiT with its distillation baked in names its step count: part of what the file is.
            // One that names a count no job can run is no model (its own bytes say so).
            if (work.kind == ModelKind::MossDiT) {
                const auto meta = header.find("__metadata__");
                if (meta != header.end() && meta->is_object() && meta->contains("foxburrow_moss_steps")) {
                    const auto& named = (*meta)["foxburrow_moss_steps"];
                    const std::string text = named.is_string() ? named.get<std::string>() : named.dump();
                    const auto* end = text.data() + text.size();
                    if (std::from_chars(text.data(), end, work.moss_steps).ptr != end || work.moss_steps < 1 ||
                        work.moss_steps > 64) {
                        content_defect = before;
                        throw std::runtime_error("names an invalid foxburrow_moss_steps '" + text + "'");
                    }
                }
            }
        }
        // An Unknown file is withdrawn from the catalog without an error, so
        // from the log alone a dropped file looked exactly like a good import.
        // Say which file, and why.
        if (work.kind == ModelKind::Unknown) {
            const auto* first = [&]() -> const std::string* {
                for (auto it = header.begin(); it != header.end(); ++it)
                    if (it.key() != "__metadata__") return &it.key();
                return nullptr;
            }();
            spdlog::warn("registry: {} classified as unknown and will NOT be advertised: {} "
                         "({} tensors, e.g. '{}')", work.path.string(), unknown_reason,
                         header.size() - (header.contains("__metadata__") ? 1 : 0),
                         first ? *first : std::string{});
        }
        if (work.sha256.empty()) {
            // Polled once per 8 MiB read, so a shutdown is not held behind a
            // multi-GB file on slow storage.
            bool cut_off = false;
            const auto stopping = [this, &cut_off](std::uintmax_t, std::uintmax_t) {
                cut_off = stopping_.load(std::memory_order_acquire);
                return !cut_off;
            };
            const auto hashes = compute_safetensors_hashes(work.path, 8 * 1024 * 1024, stopping);
            // Cut off by shutdown: no verdict on the file, so nothing is
            // marked failed or withdrawn from the bots. The next start finds
            // no row at this version and hashes it again. A read that failed
            // on its own is still a failure, whenever it happened.
            if (cut_off) return;
            if (!hashes || hashes->sha256_full.empty() || hashes->file_version != *before)
                throw std::runtime_error("full content hashing failed");
            work.sha256 = hashes->sha256_full;
            work.sha256_data = hashes->sha256_data;
        }
        // A unit's sidecars: each hashed unless the cache row already held it at this version. One that
        // is missing leaves the unit unready (a copy still under way: retried by the sweep).
        for (auto& sidecar : work.sidecars) {
            const auto version = FileVersion::read(sidecar.path);
            if (!version)
                throw std::runtime_error("the unit is incomplete: " + sidecar.path.string() + " is missing");
            if (!sidecar.sha256.empty() && sidecar.version == version) continue;
            const auto hashes = compute_safetensors_hashes(sidecar.path, 8 * 1024 * 1024,
                                                           [](std::uintmax_t, std::uintmax_t) { return true; });
            if (!hashes || hashes->sha256_full.empty() || hashes->file_version != *version)
                throw std::runtime_error("hashing " + sidecar.path.string() + " failed");
            sidecar.version = version;
            sidecar.sha256 = hashes->sha256_full;
        }
        if (FileVersion::read(work.path) != before)
            throw std::runtime_error("source changed while reading");
        work.status = HashStatus::Ready;
        auto row = fingerprint_row(work);
        if (work.kind == ModelKind::Unknown) row.extras["why"] = unknown_reason;
        ModelEntry committed = work;
        auto* cache = cache_for_dir(work.path.parent_path());
        {
            std::unique_lock lock(mu_);
            const auto live = by_path_.find(work.path.string());
            if (live != by_path_.end() && live->second == e && e->path == work.path &&
                e->hash_attempt == work.hash_attempt && e->status == in_flight &&
                FileVersion::read(work.path) == before) {
                // Liveness, version validation and every Ready index change
                // belong to one transaction. No stale second lock acquisition.
                *e = std::move(committed);
                // (set in the transaction that makes it Ready: the settle that takes the flag, whichever
                // run's end that is, comes after and sees it)
                if (e->kind != ModelKind::Embedding) drain_changes_lists_.store(true, std::memory_order_release);
                name_taken = !publish_name_locked(e, promoted);
                if (!side_kind(e->kind)) {
                    by_sha256_[hash_key(*e, work.sha256)] = e;
                    if (!work.sha256_data.empty()) by_sha256_data_[hash_key(*e, work.sha256_data)] = e;
                }
                published = true;
            }
        }
        if (!published) { fail_or_retry(); return; }
        if (name_taken)
            spdlog::warn("registry: {} verified by path and hash; another model owns its name",
                         work.path.string());
        // Disk persistence and notifications use the committed snapshot, never
        // mutable ModelEntry fields. A later move/replacement makes this row's
        // version stale, so it cannot authorize a different file after restart.
        // Kept: the payload digests, when the bytes hashed the same (a header
        // re-read for a classifier bump, or a re-hash of an unchanged file).
        if (cache) cache->put_keeping(row, kContentExtraPrefix);
        // (a use noted between the commit above and this row would be lost with the row's rewrite)
        {
            std::int32_t last_use = 0;
            {
                std::shared_lock lock(mu_);
                const auto live = by_path_.find(work.path.string());
                if (live != by_path_.end() && live->second == e) last_use = e->last_use_day;
            }
            if (last_use > work.last_use_day) set_file_extra(work.path, "lu", std::to_string(last_use));
        }
        // A file read again is said like a new one: it joins the lists only now. (The frames are the
        // inventory's coalesced deltas, a block of names per half second, not one a file.)
        // (Not a side unit: no list a client is sent holds one by this event.)
        if (EventBus* bus = bus_.load(std::memory_order_acquire); bus && !side)
            bus->publish(ModelReady{work.name, work.path.string(), work.ns});
        else if (bus && work.kind == ModelKind::Embedding)
            bus->publish(EmbeddingsChanged{});
        publish_name_promotions(promoted);
        if (reread) {
            if (before_reread.lora_arch != work.lora_arch || before_reread.kind != work.kind)
                spdlog::info("registry: {} read again: {} -> {}", work.path.string(),
                             before_reread.kind == ModelKind::LoRA ? "lora/" + arch_to_cache(before_reread.lora_arch)
                                                                  : std::string(model_kind_word(before_reread.kind)),
                             work.kind == ModelKind::LoRA ? "lora/" + arch_to_cache(work.lora_arch)
                                                          : std::string(model_kind_word(work.kind)));
            return;
        }
        // (quiet only while many files wait to be HASHED: a new file that arrives
        // during a long re-read of headers is said at info)
        if (fresh_pending_.load(std::memory_order_relaxed) > kBulkThreshold)
            spdlog::debug("registry: hashed {} [{}]", work.path.string(), work.sha256.substr(0, 10));
        else
            spdlog::info("registry: hashed {} [{}]", work.path.string(), work.sha256.substr(0, 10));
    } catch (const std::exception& error) {
        if (!published) fail_or_retry();
        spdlog::warn("registry: '{}' {}: {} ({})", work.name,
                     published ? "publication follow-up failed" : "FAILED",
                     error.what(), work.path.string());
    }
}

std::optional<ModelEntry> ModelRegistry::find_checkpoint(std::string_view name) const {
    const std::string lname = ascii_lower(name);
    {
        std::shared_lock lock(mu_);
        auto it = ckpt_by_lname_.find(lname);
        if (it != ckpt_by_lname_.end()) return *it->second;
    }
    // A MOSS-Image DiT's 8-step distilled variant: the same file under "<stem><distill_suffix>" when the
    // distillation's files are ready. The entry keeps the requested name; the pipeline reads the variant
    // from it. (The [moss] settings are read outside the registry's lock: theirs is another's.)
    const auto base = moss_distilled_base(std::string(name));
    if (base.empty()) return std::nullopt;
    const auto distill_files = moss_distill_files();
    if (distill_files.empty()) return std::nullopt;
    std::optional<ModelEntry> variant;
    {
        std::shared_lock lock(mu_);
        const bool distill_ready =
            std::all_of(distill_files.begin(), distill_files.end(), [&](const std::filesystem::path& file) {
                const auto held = by_path_.find(file.string());
                return held != by_path_.end() && held->second->status == HashStatus::Ready;
            });
        auto found = ckpt_by_lname_.find(ascii_lower(base));
        // (never of a baked file, which is distilled already: the run-time distillation would stack on it)
        if (distill_ready && found != ckpt_by_lname_.end() && found->second->kind == ModelKind::MossDiT &&
            found->second->moss_steps == 0) {
            variant = *found->second;
            variant->name = std::string(name);
        }
    }
    return variant;
}

std::optional<ModelEntry> ModelRegistry::find_lora(std::string_view name, std::string_view ns) const {
    const std::string lname = ascii_lower(name);
    std::shared_lock lock(mu_);
    if (!ns.empty())
        if (auto it = lora_by_lname_.find(index_key(ns, lname)); it != lora_by_lname_.end()) return *it->second;
    auto it = lora_by_lname_.find(lname);
    if (it == lora_by_lname_.end()) return std::nullopt;
    return *it->second;
}

std::optional<ModelEntry> ModelRegistry::find_lora_by_sha256(std::string_view sha256, std::string_view ns) const {
    const std::string h = ascii_lower(sha256);
    std::shared_lock lock(mu_);
    for (const auto& key : {index_key(ns, h), h}) {
        if (auto it = by_sha256_.find(key); it != by_sha256_.end() && it->second->kind == ModelKind::LoRA)
            return *it->second;
        if (ns.empty()) break;
    }
    // by_sha256_ holds one entry per hash, and removing that entry does not
    // re-point it at another file with the same bytes. Scan the LoRAs on a
    // miss; the bot only sends hashes this burrow advertised, so misses are rare.
    const auto viewer = Viewer::of(std::string(ns));
    for (const auto& [lname, e] : lora_by_lname_)
        if (e->sha256 == h && viewer.sees(e->ns)) return *e;
    return std::nullopt;
}

bool ModelRegistry::relocate_path(const std::filesystem::path& old_full,
                                  const std::filesystem::path& new_full)
{
    if (old_full == new_full) return true;
    // (into a place no file may have: not a move the registry follows; the file is refused where it is)
    const auto destination = visibility_of(new_full);
    if (!destination.valid) return false;
    ModelEntry moved;
    std::string old_name;
    std::string old_ns;
    bool owned_old_name = false;
    bool name_taken = false;
    bool rehash = false;
    std::vector<ModelReady> promoted;
    {
        std::unique_lock lock(mu_);
        const auto it = by_path_.find(old_full.string());
        if (it == by_path_.end()) return false;
        const auto e = it->second;
        old_name = e->name;
        old_ns = e->ns;
        const auto old_lname = name_key(*e);
        const auto& old_names = e->kind == ModelKind::LoRA ? lora_by_lname_ : ckpt_by_lname_;
        const auto old_owner = old_names.find(old_lname);
        owned_old_name = old_owner != old_names.end() && old_owner->second == e;
        if (const auto dup = by_path_.find(new_full.string());
            dup != by_path_.end() && dup->second != e) {
            const auto retired = dup->second;
            withdraw_name_locked(true, name_key(*retired), retired, promoted);
            withdraw_name_locked(false, name_key(*retired), retired, promoted);
            erase_index_if(by_sha256_, hash_key(*retired, retired->sha256), retired);
            erase_index_if(by_sha256_data_, hash_key(*retired, retired->sha256_data), retired);
            by_path_.erase(dup);
        }
        // A directory move or case-only rename does not surrender logical
        // ownership while its destination version is being verified.
        if (old_lname != index_key(destination.ns, ascii_lower(new_full.stem().string()))) {
            withdraw_name_locked(true, old_lname, e, promoted);
            withdraw_name_locked(false, old_lname, e, promoted);
        }
        by_path_.erase(old_full.string());
        // (into another namespace: its hashes are keyed there from here on)
        if (e->ns != destination.ns) {
            erase_index_if(by_sha256_, hash_key(*e, e->sha256), e);
            erase_index_if(by_sha256_data_, hash_key(*e, e->sha256_data), e);
            e->ns = destination.ns;
        }
        e->path = new_full;
        e->name = new_full.stem().string();
        const auto destination_version = FileVersion::read(new_full);
        // SAME INODE, SAME SIZE, SAME MTIME = SAME BYTES. A rename bumps ctime
        // and nothing else: it never writes data, and a write that changed
        // the content would have moved mtime. So a destination that differs
        // from the captured version ONLY in ctime is the same file, and its
        // digest is still proof of its bytes. Re-hashing it bought nothing
        // and cost a 1.5 s advertisement gap per file, and a full re-hash of
        // every bulk reorganisation (561 files on maltose at ~100/min).
        // Anything else -- a different inode (mv'd over), a different mtime
        // (rewritten in place), a different size -- still re-hashes below.
        const bool same_bytes =
            e->file_version && destination_version && same_written_bytes(*destination_version, *e->file_version);
        if (e->file_version != destination_version && !same_bytes) {
            erase_index_if(by_sha256_, hash_key(*e, e->sha256), e);
            erase_index_if(by_sha256_data_, hash_key(*e, e->sha256_data), e);
            e->sha256.clear();
            e->sha256_data.clear();
            // Pending entries already have a queue item. A Hashing worker
            // captured the old path and must lose publication authority.
            rehash = e->status != HashStatus::Pending;
            if (rehash) {
                std::lock_guard qlock(q_mu_);
                enqueue_locked(e, /*reread=*/false);
                ++e->hash_attempt;
                e->status = HashStatus::Pending;
            }
        }
        e->file_version = destination_version;
        by_path_[new_full.string()] = e;

        // The same incumbent policy governs immediate relocation, cached
        // discovery and the subsequent classified Ready publication.
        name_taken = !publish_name_locked(e, promoted);
        if (e->status == HashStatus::Ready) {
            if (!e->sha256.empty()) by_sha256_.try_emplace(hash_key(*e, e->sha256), e);
            if (!e->sha256_data.empty()) by_sha256_data_.try_emplace(hash_key(*e, e->sha256_data), e);
        }
        moved = *e;
    }
    if (rehash) { note_hash_enqueued(); q_cv_.notify_one(); }

    // Persist the complete classification snapshot, including explicit false
    // flags and empty metadata. A classifier version alone is not a result.
    // The old row goes with it: same bytes, same payload digests.
    auto* old_cache = cache_for_dir(old_full.parent_path());
    // (a file still to be read again keeps its row too, at the revision it was read under: its hash is
    // proof of the same bytes, and without the row the next start would hash it whole)
    if ((moved.status == HashStatus::Ready || moved.status == HashStatus::Rereading) && !moved.sha256.empty()) {
        if (auto* cache = cache_for_dir(new_full.parent_path())) {
            const auto previous = old_cache ? old_cache->get(old_full.filename().string())
                                            : std::optional<FpRow>{};
            cache->put_keeping(superseding_row(moved, previous), kContentExtraPrefix);
        }
    }
    if (old_cache) old_cache->erase_entry(old_full.filename().string());

    if (name_taken)
        spdlog::warn("registry: '{}' moved to {} but another model owns its name",
                     moved.name, new_full.string());
    spdlog::info("registry: '{}' moved {} -> {} ({})", moved.name,
                 old_full.string(), new_full.string(),
                 moved.status == HashStatus::Ready ? "verified identity retained"
                 : moved.status == HashStatus::Rereading ? "hash retained, header still to be read again"
                 : "verification pending");
    if (old_ns != moved.ns) {
        // Into another namespace: gone from the old one's lists, in the new one's when it is ready
        // (never a rename: no client sees both).
        if (EventBus* bus = bus_.load(std::memory_order_acquire)) {
            if (owned_old_name) bus->publish(ModelRemoved{std::string{}, std::string{}, old_name, old_ns});
            if (!name_taken && moved.status == HashStatus::Ready)
                bus->publish(ModelReady{moved.name, moved.path.string(), moved.ns});
        }
    } else if (old_name == moved.name) {
        // Other bytes under the same name: the name is nobody's until they are hashed, and the lists
        // must hear of it (an entry that is not Ready owns no name).
        if (EventBus* bus = bus_.load(std::memory_order_acquire); bus && owned_old_name
                && moved.status != HashStatus::Ready)
            bus->publish(ModelRemoved{std::string{}, std::string{}, old_name, old_ns});
    } else {
        if (EventBus* bus = bus_.load(std::memory_order_acquire)) {
            if (owned_old_name && !name_taken && moved.status == HashStatus::Ready)
                bus->publish(ModelRenamed{old_name, moved.name, moved.sha256,
                                          moved.kind == ModelKind::LoRA, moved.ns});
            else if (owned_old_name)
                bus->publish(ModelRemoved{std::string{}, std::string{}, old_name, old_ns});
            if (!owned_old_name && !name_taken && moved.status == HashStatus::Ready)
                bus->publish(ModelReady{moved.name, moved.path.string(), moved.ns});
        }
    }
    publish_name_promotions(promoted);
    return true;
}

RenameResult ModelRegistry::rename_lora_by_stem(std::string_view old_stem,
                                                std::string_view new_stem,
                                                bool do_disk_rename, std::string_view ns)
{
    const std::string lold = index_key(ns, ascii_lower(old_stem));
    const std::string lnew = index_key(ns, ascii_lower(new_stem));

    std::filesystem::path old_path, new_path;
    std::string new_name, sha256;               // captured under lock, used after
    ModelEntry moved;
    bool rehash = false;
    std::vector<ModelReady> promoted;
    {
        std::unique_lock lock(mu_);                 // exclusive — re-keying maps

        auto it = lora_by_lname_.find(lold);
        if (it == lora_by_lname_.end()) return RenameResult::SourceMissing;
        std::shared_ptr<ModelEntry> e = it->second; // SAME shared_ptr — identity kept

        if (e->status != HashStatus::Ready) return RenameResult::NotReady;
        if (lora_by_lname_.count(lnew))     return RenameResult::DestExists;

        old_path = e->path;
        new_path = old_path.parent_path() /
                   (std::string(new_stem) + old_path.extension().string());

        if (do_disk_rename) {
            std::error_code ec;
            if (std::filesystem::exists(new_path, ec))
                return RenameResult::DestExists;     // no clobber
            std::filesystem::rename(old_path, new_path, ec);
            if (ec) {
                spdlog::warn("registry: rename '{}' -> '{}' failed: {}",
                             old_path.string(), new_path.string(), ec.message());
                return RenameResult::DiskError;
            }
        } else {
            // Cookie-pairing path: the file was already moved out-of-band.
            std::error_code ec;
            if (!std::filesystem::exists(new_path, ec))
                return RenameResult::DiskError;
        }

        // Re-key the same owner; a changed version requires new proof before
        // the destination can be advertised under a content hash.
        by_path_.erase(old_path.string());
        withdraw_name_locked(true, lold, e, promoted);
        e->path = new_path;
        e->name = new_path.stem().string();
        const auto destination_version = FileVersion::read(new_path);
        rehash = e->file_version != destination_version;
        if (rehash) {
            erase_index_if(by_sha256_, hash_key(*e, e->sha256), e);
            erase_index_if(by_sha256_data_, hash_key(*e, e->sha256_data), e);
            e->sha256.clear();
            e->sha256_data.clear();
            std::lock_guard qlock(q_mu_);
            enqueue_locked(e, /*reread=*/false);
            ++e->hash_attempt;
            e->status = HashStatus::Pending;
        }
        e->file_version = destination_version;
        by_path_[new_path.string()] = e;
        publish_name_locked(e, promoted);  // destination was checked under this lock

        new_name = e->name;
        sha256   = e->sha256;
        moved    = *e;
    }  // release registry lock before touching the fpcache / publishing

    if (rehash) { note_hash_enqueued(); q_cv_.notify_one(); }

    // Move complete classification fields with the row, and the payload
    // digests the old row held for the same bytes. A changed version
    // has no digest until the queued verification replaces it. The
    // cache keys rows by FULL filename (see process_entry: r.file =
    // e->path.filename()), so pass filenames-with-extension, not stems.
    if (auto* cache = cache_for_dir(new_path.parent_path())) {
        cache->put_keeping(superseding_row(moved, cache->get(old_path.filename().string())),
                           kContentExtraPrefix);
        cache->erase_entry(old_path.filename().string());
    }

    spdlog::info("registry: renamed LoRA '{}' -> '{}' ({})", old_path.stem().string(),
                 new_name, rehash ? "verification pending" : "verified identity retained");

    // Publish so the WS layer emits a `renamed` inventory_delta (a re-key, not a
    // remove+add). Both the WS command and the inotify cookie path funnel here,
    // so the event is published exactly once per rename.
    // (Other bytes at the destination: the old name is gone, and the new one is said when it is hashed.)
    if (EventBus* bus = bus_.load(std::memory_order_acquire)) {
        if (rehash) bus->publish(ModelRemoved{std::string{}, std::string{}, std::string(old_stem), std::string(ns)});
        else bus->publish(ModelRenamed{std::string(old_stem), new_name, sha256, true, std::string(ns)});
    }
    publish_name_promotions(promoted);

    return RenameResult::Ok;
}

std::string ModelRegistry::read_metadata_json(const std::filesystem::path& path) {
    const auto version = FileVersion::read(path);
    if (!version) return {};
    std::uint64_t header_bytes = 0;
    const auto header = read_safetensors_header(path, header_bytes, *version);
    const auto metadata = header.find("__metadata__");
    if (metadata == header.end() || !metadata->is_object() || metadata->empty()) return {};
    // Whatever bytes the file's author put there: never throw on bad UTF-8.
    return metadata->dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::optional<ModelEntry> ModelRegistry::find_by_hash(std::string_view hash, std::string_view ns) const {
    if (hash.empty()) return std::nullopt;
    const std::string h(hash);
    std::shared_lock lock(mu_);
    // (the asker's namespace first, then the default's)
    for (const auto& key : {index_key(ns, h), h}) {
        if (auto it = by_sha256_.find(key); it != by_sha256_.end()) return *it->second;
        if (auto it = by_sha256_data_.find(key); it != by_sha256_data_.end()) return *it->second;
        if (ns.empty()) break;
    }
    // Short-hash (A1111 UI) prefix: first >=10 hex chars of the full sha256.
    // Linear scan of the (Ready-only) full-hash index — detail lookups are
    // rare and per-key, so the O(n) fallback is acceptable.
    if (h.size() >= 10) {
        const auto viewer = Viewer::of(std::string(ns));
        for (const auto& [key, e] : by_sha256_)
            if (viewer.sees(e->ns) && e->sha256.compare(0, h.size(), h) == 0) return *e;
    }
    return std::nullopt;
}

void ModelRegistry::prioritize_known(std::string_view name_or_sha256, std::string_view ns) {
    if (name_or_sha256.empty()) return;
    // Nothing is queued or in a hasher (the usual state): no file can be waiting, so the unknown stems
    // of every cache map and every refused name cost one comparison.
    if (hash_done_.load(std::memory_order_relaxed) >= hash_total_.load(std::memory_order_relaxed)) return;
    // (a MOSS DiT's distilled variant is its base file under another name)
    const std::string moss_base = moss_distilled_base(std::string(name_or_sha256));
    const auto viewer = Viewer::of(std::string(ns));
    std::vector<std::filesystem::path> waiting;
    {
        std::shared_lock lock(mu_);
        for (const auto& [path, e] : by_path_) {
            if (e->status == HashStatus::Ready || e->status == HashStatus::Failed) continue;
            if (!viewer.sees(e->ns)) continue;   // (the asking namespace's files and the default's)
            if (ascii_iequals(e->name, name_or_sha256) || (!e->sha256.empty() && ascii_iequals(e->sha256, name_or_sha256)) ||
                (!moss_base.empty() && ascii_iequals(e->name, moss_base)))
                waiting.push_back(e->path);
        }
    }
    // (mu_ released: prioritize takes it, then q_mu_)
    for (const auto& path : waiting) prioritize(path);
}

ModelFamily lora_family_for(ModelFamily job_family) {
    switch (job_family) {
        case ModelFamily::ZImage: case ModelFamily::Flux2: case ModelFamily::Anima: case ModelFamily::LTX:
        case ModelFamily::MinimaxH3: case ModelFamily::Moss:
            return job_family;
        default:
            return ModelFamily::SDXL;
    }
}

std::optional<std::string> lora_family_refusal(const ModelEntry& lora, std::string_view asked,
                                               ModelFamily job_family) {
    const ModelFamily want = lora_family_for(job_family);
    if (lora.lora_arch && *lora.lora_arch != want)
        return "lora '" + std::string(asked) + "' arch=" + std::string(family_to_string(*lora.lora_arch))
            + " doesn't match " + std::string(family_to_string(want));
    // A LoRA no test of the classifier knows has no architecture. It goes where the classifier's old
    // default ("sdxl") let it go, an SD UNet job, and nowhere else: every family with a transformer has a
    // test that knows every spelling its loader reads.
    if (!lora.lora_arch && want != ModelFamily::SDXL && want != ModelFamily::SD15)
        return "lora '" + std::string(asked) + "' is of no architecture this burrow recognises; it cannot be used on "
            + std::string(family_to_string(want));
    return std::nullopt;
}

void ModelRegistry::prioritize(const std::filesystem::path& path) {
    std::shared_ptr<ModelEntry> target;
    {
        std::shared_lock lock(mu_);
        const auto it = by_path_.find(path.string());
        if (it == by_path_.end()) return;
        target = it->second;
    }
    std::lock_guard ql(q_mu_);
    // Linear walks are fine: the backlog is bounded by the file count under
    // the configured model dirs (hundreds of thousands at most), and this
    // runs only when a refused request named a file that is not ready.
    // (To the very front, ahead of everything: a job was refused for it.)
    if (const auto it = std::find_if(reread_.begin(), reread_.end(),
                                     [&](const auto& queued) { return queued.second == target; });
        it != reread_.end()) {
        reread_.erase(it);
        prioritized_.push_front({target, /*fresh=*/false});
    } else if (const auto it2 = std::find(fresh_.begin(), fresh_.end(), target); it2 != fresh_.end()) {
        fresh_.erase(it2);
        prioritized_.push_front({target, /*fresh=*/true});
    } else if (const auto it3 = std::find_if(prioritized_.begin(), prioritized_.end(),
                                             [&](const Queued& queued) { return queued.entry == target; });
               it3 != prioritized_.end() && it3 != prioritized_.begin()) {
        auto queued = std::move(*it3);
        prioritized_.erase(it3);
        prioritized_.push_front(std::move(queued));
    } else {
        return;   // not queued (in a hasher, or done), or at the front already
    }
    q_cv_.notify_one();
}

ModelRegistry::Stats ModelRegistry::stats() const {
    Stats s;
    std::shared_lock lock(mu_);
    for (const auto& [_, e] : by_path_) {
        if (e->kind == ModelKind::SDXLCheckpoint) {
            ++s.total_checkpoints;
            if (e->status == HashStatus::Ready) ++s.ready_checkpoints;
        } else if (e->kind == ModelKind::LoRA) {
            if (is_private_lora(e->path)) continue;   // the counts are of the catalogue
            ++s.total_loras;
            if (e->status == HashStatus::Ready) ++s.ready_loras;
        }
        if (e->status == HashStatus::Failed) ++s.failed;
    }
    return s;
}

// NOTE: the four list/name accessors below return ONLY Ready entries. They feed
// every "usable inventory" consumer — the REST list endpoints, the WS inventory
// frames, and the capability advertisement — and an unhashed model has an empty
// sha256 and must not be listed, advertised, or routed work until hashing
// completes. The unfiltered view (with per-entry status) is list_known(), used by
// stats() and the admin `?include_unhashed=1` debug path.
std::optional<ModelEntry> ModelRegistry::default_checkpoint() const {
    std::shared_lock lock(mu_);
    const ModelEntry* first = nullptr;
    for (const auto& [lname, e] : ckpt_by_lname_)   // (every owner of a name is Ready)
        if (!first || e->name < first->name) first = e.get();
    return first ? std::optional<ModelEntry>{*first} : std::nullopt;
}

std::vector<ModelEntry> ModelRegistry::ready_checkpoints() const {
    std::vector<ModelEntry> out;
    {
        std::shared_lock lock(mu_);
        out.reserve(ckpt_by_lname_.size());
        for (const auto& [lname, e] : ckpt_by_lname_) out.push_back(*e);   // (every owner of a name is Ready)
    }
    std::sort(out.begin(), out.end(), [](const ModelEntry& a, const ModelEntry& b) { return a.name < b.name; });
    return out;
}

std::optional<std::string> ModelRegistry::admitted_namespace(const std::filesystem::path& file) const {
    auto visibility = visibility_of(file);
    if (visibility.valid) return std::move(visibility.ns);
    std::lock_guard refused(refused_ns_mu_);
    if (refused_ns_dirs_.insert(file.parent_path().string()).second)
        spdlog::error("registry: {} is under {}/ but in no namespace (a namespace is [a-z0-9_-]{{1,32}}, "
                      "files go in {}/<name>/): its files are NOT registered",
                      file.parent_path().string(), kNamespaceDirName, kNamespaceDirName);
    return std::nullopt;
}

Visibility ModelRegistry::visibility_of(const std::filesystem::path& file) const {
    const std::string& path = file.native();
    for (const auto& root : visibility_roots_) {
        if (path.size() <= root.prefix.size() || path.compare(0, root.prefix.size(), root.prefix) != 0) continue;
        std::string_view rest(path);
        rest.remove_prefix(root.prefix.size());
        Visibility out;
        const std::string ns_dir = std::string(kNamespaceDirName) + "/";
        if (rest.substr(0, ns_dir.size()) == ns_dir) {
            rest.remove_prefix(ns_dir.size());
            const auto slash = rest.find('/');
            if (slash == std::string_view::npos || !valid_namespace(rest.substr(0, slash))) {
                out.valid = false;
                return out;
            }
            out.ns = std::string(rest.substr(0, slash));
            rest.remove_prefix(slash + 1);
        }
        const std::string private_dir = std::string(kPrivateLoraDirName) + "/";
        out.is_private = root.lora && rest.size() > private_dir.size() &&
                         rest.substr(0, private_dir.size()) == private_dir;
        return out;
    }
    return {};
}

bool ModelRegistry::shadowed_locked(const ModelEntry& e, const Viewer& viewer) const {
    return e.ns.empty() && !viewer.ns.empty() && !viewer.every &&
           lora_by_lname_.count(index_key(viewer.ns, ascii_lower(e.name))) > 0;
}

ModelRegistry::PrivateLoras ModelRegistry::private_loras(const Viewer& viewer) const {
    std::set<std::string> hashes, names;
    {
        std::shared_lock lock(mu_);
        for (const auto& [_, e] : by_path_) {
            if (e->kind != ModelKind::LoRA || e->status != HashStatus::Ready || !viewer.sees(e->ns)) continue;
            if (e->sha256.empty() || !is_private_lora(e->path)) continue;
            hashes.insert(e->sha256);
            names.insert(e->name);
        }
    }
    return {{hashes.begin(), hashes.end()}, {names.begin(), names.end()}};
}

std::vector<std::filesystem::path> ModelRegistry::private_lora_files(std::string_view sha256,
                                                                    const Viewer& viewer) const {
    const std::string wanted = ascii_lower(sha256);
    std::vector<std::filesystem::path> files;
    std::shared_lock lock(mu_);
    for (const auto& [_, e] : by_path_) {
        if (e->kind != ModelKind::LoRA || e->status != HashStatus::Ready || !viewer.sees(e->ns)) continue;
        if (e->sha256 == wanted && is_private_lora(e->path)) files.push_back(e->path);
    }
    return files;
}

std::vector<ModelEntry> ModelRegistry::list_loras_of_arch(std::optional<ModelFamily> arch,
                                                          const Viewer& viewer) const {
    std::vector<ModelEntry> out;
    std::shared_lock lock(mu_);
    out.reserve(lora_by_lname_.size());
    for (auto& [_, e] : lora_by_lname_) {
        if (e->status != HashStatus::Ready || is_private_lora(e->path)) continue;
        if (!viewer.sees(e->ns) || shadowed_locked(*e, viewer)) continue;
        if (!arch || e->lora_arch == arch) out.push_back(*e);
    }
    std::sort(out.begin(), out.end(),
              [](const ModelEntry& a, const ModelEntry& b){ return a.name < b.name; });
    return out;
}

std::vector<ModelEntry> ModelRegistry::list_known(ModelKind kind, std::optional<ModelFamily> lora_arch,
                                                  const Viewer& viewer) const {
    std::vector<ModelEntry> out;
    {
        std::shared_lock lock(mu_);
        // (every status, but still the catalogue: private LoRAs are in no listing)
        for (const auto& [_, e] : by_path_) {
            if (e->kind != kind || !viewer.sees(e->ns)) continue;
            if (kind == ModelKind::LoRA && (is_private_lora(e->path) || (lora_arch && e->lora_arch != lora_arch))) continue;
            out.push_back(*e);
        }
    }
    std::sort(out.begin(), out.end(),
              [](const ModelEntry& a, const ModelEntry& b){ return a.name < b.name; });
    return out;
}

std::vector<ModelEntry> ModelRegistry::find_known(const std::vector<std::string>& keys,
                                                  const Viewer& viewer) const {
    std::unordered_set<std::string> wanted;
    std::vector<std::string> short_hashes;   // (a prefix: matched by comparison, not by lookup)
    for (const auto& key : keys) {
        if (key.empty()) continue;
        auto k = ascii_lower(key);
        if (k.size() >= 10 && k.size() < 64 && std::all_of(k.begin(), k.end(), [](char c) { return std::isxdigit(static_cast<unsigned char>(c)); }))
            short_hashes.push_back(k);
        wanted.insert(std::move(k));
    }
    std::vector<ModelEntry> out;
    if (wanted.empty()) return out;
    std::shared_lock lock(mu_);
    for (const auto& [_, e] : by_path_) {
        // (the catalogue's files: no side unit, no embedding, no private LoRA)
        if (side_kind(e->kind) || (e->kind == ModelKind::LoRA && is_private_lora(e->path))) continue;
        if (!viewer.sees(e->ns)) continue;
        bool hit = wanted.count(ascii_lower(e->name)) || (!e->sha256.empty() && wanted.count(e->sha256)) ||
                   (!e->sha256_data.empty() && wanted.count(e->sha256_data));
        for (std::size_t i = 0; !hit && i < short_hashes.size(); ++i)
            hit = e->sha256.compare(0, short_hashes[i].size(), short_hashes[i]) == 0;
        if (hit) out.push_back(*e);
    }
    lock.unlock();
    std::sort(out.begin(), out.end(), [](const ModelEntry& a, const ModelEntry& b) { return a.name < b.name; });
    return out;
}

std::optional<ModelEntry> ModelRegistry::find_ready(ModelKind kind, std::string_view name) const {
    std::shared_lock lock(mu_);
    for (const auto& [path, e] : side_units_)
        if (e->kind == kind && e->status == HashStatus::Ready && e->name == name) return *e;
    return std::nullopt;
}

std::vector<std::string> ModelRegistry::ready_names(ModelKind kind) const {
    std::set<std::string> names;
    {
        std::shared_lock lock(mu_);
        for (const auto& [path, e] : side_units_)
            if (e->kind == kind && e->status == HashStatus::Ready) names.insert(e->name);
    }
    return {names.begin(), names.end()};
}

std::vector<std::string> ModelRegistry::unit_names(ModelKind kind) const {
    std::set<std::string> names;
    {
        std::shared_lock lock(mu_);
        for (const auto& [path, e] : side_units_)
            if (e->kind == kind && e->status != HashStatus::Failed) names.insert(e->name);
    }
    return {names.begin(), names.end()};
}

void ModelRegistry::fail_entry_locked(const std::shared_ptr<ModelEntry>& e, std::optional<FileVersion> defect,
                                      Departure& departure) {
    const auto& names = e->kind == ModelKind::LoRA ? lora_by_lname_ : ckpt_by_lname_;
    const auto owner = names.find(name_key(*e));
    if (owner != names.end() && owner->second == e) {
        departure.name = e->name;
        departure.ns = e->ns;
    }
    e->status = HashStatus::Failed;
    e->defect_version = std::move(defect);
    // (a model file that failed may have left a list; a side unit that failed was on none, and one tried
    // again at every sweep must not cost every bot an inventory)
    if (!side_kind(e->kind)) drain_changes_lists_.store(true, std::memory_order_release);
    publish_name_locked(e, departure.promoted);
    erase_index_if(by_sha256_, hash_key(*e, e->sha256), e);
    erase_index_if(by_sha256_data_, hash_key(*e, e->sha256_data), e);
}

void ModelRegistry::publish_departure(const Departure& departure) {
    // (a failure can leave no Ready successor: the retired name is said even then; the inventory consumer
    // reconciles its current owner)
    if (departure.name) {
        if (EventBus* bus = bus_.load(std::memory_order_acquire))
            bus->publish(ModelRemoved{std::string{}, std::string{}, *departure.name, departure.ns});
    }
    publish_name_promotions(departure.promoted);
}

void ModelRegistry::withdraw_unreadable() {
    for (const auto& [path, read_failed] : take_model_files_unreadable()) {
        int err = 0;
        std::optional<FileVersion> opened_version;   // (of the file that opened: a failed read is judged by it)
        if (const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC); fd >= 0) {
            opened_version = FileVersion::read_descriptor(fd);
            ::close(fd);
            // (an open that failed and opens now: a failure of a moment, or a file written there since,
            // whose own events answer)
            if (!read_failed) continue;
        } else {
            err = errno;
            if (machine_errno(err)) continue;   // (the machine's failure says nothing of the file: kept)
            if (err == ENOENT || err == ENOTDIR) {
                // (gone from its path, whatever its watcher heard: forgotten, as its removal would have been)
                forget_path(path.string());
                continue;
            }
        }
        Departure departure;
        {
            std::unique_lock lock(mu_);
            const auto it = by_path_.find(path.string());
            // (only a Ready entry: one being read fails by its own read; one unknown is no file of ours)
            if (it == by_path_.end() || it->second->status != HashStatus::Ready) continue;
            // (a READ that failed of a file that opens: withdrawn only while it is still the file the entry
            // is of, the bytes that would not read; a file put there since is its own events' to answer)
            if (opened_version && (!it->second->file_version ||
                                   !same_written_bytes(*opened_version, *it->second->file_version)))
                continue;
            fail_entry_locked(it->second, std::nullopt, departure);
        }
        if (auto* cache = cache_for_dir(path.parent_path())) cache->erase_entry(path.filename().string());
        withdrawn_[path.string()] = Withdrawn{std::chrono::steady_clock::now() + kWithdrawnFirstTry,
                                              kWithdrawnFirstTry, read_failed};
        spdlog::warn("registry: {} cannot be read ({}): withdrawn until a read of it succeeds", path.string(),
                     err ? std::generic_category().message(err) : std::string("a read of it failed"));
        publish_departure(departure);
    }
}

namespace {
// Whether a withdrawn file can be read again, by the cheapest look that answers: it opens; and for one whose READ
// failed, its first and its last block read too (a file that opens may still not read; the whole file is read
// by the hash that follows). 0, or the errno that says no.
int read_again_errno(const std::string& path, bool read_failed) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return errno;
    int err = 0;
    if (read_failed) {
        struct stat st{};
        char block[4096];
        if (::fstat(fd, &st) != 0) {
            err = errno;
        } else {
            const auto size = static_cast<std::uint64_t>(st.st_size);
            const auto first = std::min<std::uint64_t>(size, sizeof block);
            const auto last_at = size > sizeof block ? size - sizeof block : 0;
            // (the first block, and the last when it is another; a short read is a failure too: the file is
            // not what its size says)
            for (const auto at : {std::uint64_t{0}, last_at}) {
                const auto want = static_cast<std::size_t>(at == 0 ? first : size - at);
                if (want == 0) continue;
                ssize_t got;
                do { got = ::pread(fd, block, want, static_cast<off_t>(at)); } while (got < 0 && errno == EINTR);
                if (got < 0) { err = errno; break; }
                if (static_cast<std::size_t>(got) != want) { err = EIO; break; }
                if (last_at == 0) break;
            }
        }
    }
    ::close(fd);
    return err;
}
}  // namespace

std::vector<std::filesystem::path> ModelRegistry::readable_again() {
    std::vector<std::filesystem::path> again;
    bool sweep = false;   // (one sweep for every side unit that reads again in this pass)
    const auto now = std::chrono::steady_clock::now();
    for (auto it = withdrawn_.begin(); it != withdrawn_.end();) {
        if (now < it->second.next) { ++it; continue; }
        // (kept until the file is Ready again or gone: a read of it under way is waited for, one that failed
        // again is tried again on the doubling wait)
        std::optional<HashStatus> status;
        bool side_unit = false;
        bool judged = false;   // (Failed WITH a defect: its bytes were read and judged, no unreadable file)
        {
            std::shared_lock lock(mu_);
            if (const auto entry = by_path_.find(it->first); entry != by_path_.end()) {
                status = entry->second->status;
                side_unit = side_kind(entry->second->kind);
                judged = entry->second->defect_version.has_value();
            }
        }
        if ((status == HashStatus::Ready) || (status == HashStatus::Failed && judged)) {
            it = withdrawn_.erase(it);
            continue;
        }
        const auto later = [&] {
            it->second.wait = std::min(it->second.wait * 2, kWithdrawnLongestWait);
            it->second.next = now + it->second.wait;
            ++it;
        };
        if (!status) {
            // (no entry: gone from its path, or between its tracking again and the settle that registers it;
            // only the file's absence lets it go)
            const int err = read_again_errno(it->first, /*read_failed=*/false);
            if (err == ENOENT || err == ENOTDIR || err == EISDIR || err == ELOOP) { it = withdrawn_.erase(it); continue; }
            later();
            continue;
        }
        if (*status != HashStatus::Failed) { later(); continue; }
        const int err = read_again_errno(it->first, it->second.read_failed);
        if (err == ENOENT || err == ENOTDIR) {
            forget_path(it->first);
            it = withdrawn_.erase(it);
            continue;
        }
        if (err != 0) { later(); continue; }
        // (what the watcher does not track itself, a side unit or a file not .safetensors (a .pth upscaler,
        // say), is the sweep's: it reads a failed one again, with its sidecars and its kind)
        if (side_unit || std::filesystem::path(it->first).extension() != ".safetensors" ||
            under_side_root(it->first)) {
            spdlog::info("registry: {} reads again: the sweep reads it", it->first);
            sweep = true;
        } else {
            spdlog::info("registry: {} reads again: read again once it settles", it->first);
            again.emplace_back(it->first);
        }
        later();
    }
    if (sweep) request_reconcile(std::chrono::milliseconds(0), /*full=*/false);
    return again;
}

std::optional<ModelEntry> ModelRegistry::ready_file(const std::filesystem::path& path) const {
    std::shared_lock lock(mu_);
    const auto it = by_path_.find(path.string());
    if (it == by_path_.end() || it->second->status != HashStatus::Ready) return std::nullopt;
    return *it->second;
}

bool ModelRegistry::known_file(const std::filesystem::path& path) const {
    std::shared_lock lock(mu_);
    const auto it = by_path_.find(path.string());
    return it != by_path_.end() && it->second->status != HashStatus::Failed;
}

LoraVerdict ModelRegistry::lora_verdict(const std::filesystem::path& path, std::string_view sha256) const {
    // (the file on disk first, then its entry under the lock: a file replaced in between is of another
    // version, which says Pending, never a verdict of the wrong bytes)
    const auto now = FileVersion::read(path);
    if (!now) return LoraVerdict::Pending;
    std::shared_lock lock(mu_);
    const auto it = by_path_.find(path.string());
    if (it == by_path_.end()) return LoraVerdict::Pending;
    const auto& e = *it->second;
    const auto of_it = [&](const std::optional<FileVersion>& v) { return v && same_written_bytes(*now, *v); };
    if (e.status == HashStatus::Ready && of_it(e.file_version))
        return e.kind == ModelKind::LoRA && ascii_iequals(e.sha256, sha256) ? LoraVerdict::Ready : LoraVerdict::Never;
    if (e.status == HashStatus::Failed && of_it(e.defect_version)) return LoraVerdict::Never;
    if (e.status == HashStatus::Failed && !e.defect_version && of_it(e.file_version)) return LoraVerdict::Unreadable;
    return LoraVerdict::Pending;
}

bool ModelRegistry::read_failed_file(const std::filesystem::path& path) const {
    std::shared_lock lock(mu_);
    const auto it = by_path_.find(path.string());
    // (Failed with no defect recorded: the READING failed, and the next sweep tries the file again.
    // One whose own bytes are wrong carries its defect and is no file of this burrow's until it changes.)
    return it != by_path_.end() && it->second->status == HashStatus::Failed && !it->second->defect_version;
}

bool ModelRegistry::reading_files(ModelKind kind) const {
    std::shared_lock lock(mu_);
    for (const auto& [path, e] : by_path_) {
        // (a file read again is of the kind it was; one not yet read is of none, unless its root says)
        if (e->status == HashStatus::Rereading && e->kind == kind) return true;
        if ((e->status == HashStatus::Pending || e->status == HashStatus::Hashing) &&
            (e->kind == kind || e->kind == ModelKind::Unknown))
            return true;
    }
    return false;
}

std::optional<ModelEntry> ModelRegistry::find_embedding(std::string_view sha256, std::string_view ns) const {
    const std::string key = ascii_lower(sha256);
    const auto viewer = Viewer::of(std::string(ns));
    std::shared_lock lock(mu_);
    for (const auto& [path, e] : side_units_)
        if (e->kind == ModelKind::Embedding && e->status == HashStatus::Ready && e->sha256 == key &&
            viewer.sees(e->ns))
            return *e;
    return std::nullopt;
}

ModelRegistry::EmbeddingSet ModelRegistry::embeddings(const Viewer& viewer) const {
    std::set<std::string> hashes;
    {
        std::shared_lock lock(mu_);
        for (const auto& [path, e] : side_units_)
            if (e->kind == ModelKind::Embedding && e->status == HashStatus::Ready && viewer.sees(e->ns))
                hashes.insert(e->sha256);
    }
    EmbeddingSet set;
    set.hashes.assign(hashes.begin(), hashes.end());
    set.stamp = 14695981039346656037ull;   // (FNV-1a over the sorted hashes)
    for (const auto& hash : set.hashes)
        for (const char c : hash) set.stamp = (set.stamp ^ static_cast<unsigned char>(c)) * 1099511628211ull;
    return set;
}

namespace {
std::atomic<ModelRegistry*> g_unit_registry{nullptr};
}

void set_unit_registry(ModelRegistry* registry) { g_unit_registry.store(registry, std::memory_order_release); }

std::optional<ModelEntry> ready_unit(ModelKind kind, std::string_view name) {
    const auto* registry = g_unit_registry.load(std::memory_order_acquire);
    return registry ? registry->find_ready(kind, name) : std::nullopt;
}

std::vector<std::string> ready_unit_names(ModelKind kind) {
    const auto* registry = g_unit_registry.load(std::memory_order_acquire);
    return registry ? registry->ready_names(kind) : std::vector<std::string>{};
}

std::optional<ModelEntry> ready_file(const std::filesystem::path& path) {
    const auto* registry = g_unit_registry.load(std::memory_order_acquire);
    return registry ? registry->ready_file(path) : std::nullopt;
}

Adoption adopt_written(const std::filesystem::path& file, const SafetensorsHashes& hashes) {
    auto* registry = g_unit_registry.load(std::memory_order_acquire);
    // (a tool with no registry: nothing reads the file, so nothing makes it ready; kept, as it was)
    return registry ? registry->adopt_written(file, hashes) : Adoption::Reading;
}

LoraVerdict lora_verdict(const std::filesystem::path& path, std::string_view sha256) {
    const auto* registry = g_unit_registry.load(std::memory_order_acquire);
    return registry ? registry->lora_verdict(path, sha256) : LoraVerdict::Pending;
}

bool known_file(const std::filesystem::path& path) {
    const auto* registry = g_unit_registry.load(std::memory_order_acquire);
    if (registry) return registry->known_file(path);
    // (a tool that runs a pipeline with no registry: the disk is all there is to ask)
    std::error_code error;
    return std::filesystem::is_regular_file(path, error);
}

std::string default_unit_name(ModelKind kind) {
    const auto names = ready_unit_names(kind);
    if (names.empty()) return {};
    const std::string_view usual = kind == ModelKind::Upscaler ? "RealESRGAN_x2plus"
                                 : kind == ModelKind::Tagger ? "JTP-3"
                                 : kind == ModelKind::BgRemover ? "RMBG-2.0" : "";
    return std::find(names.begin(), names.end(), usual) != names.end() ? std::string(usual) : names.front();
}

FileContentIdentity content_identity(const ModelEntry& entry) {
    if (entry.status != HashStatus::Ready || !entry.file_version || entry.sha256.empty())
        throw std::logic_error("file has no registered identity (it is not a Ready file): " + entry.path.string());
    return FileContentIdentity{entry.path, *entry.file_version, entry.sha256};
}

FileContentIdentity content_identity(const ModelEntry& unit, const std::filesystem::path& member) {
    if (member == unit.path) return content_identity(unit);
    for (const auto& sidecar : unit.sidecars)
        if (sidecar.path == member) {
            if (unit.status != HashStatus::Ready || !sidecar.version || sidecar.sha256.empty())
                throw std::logic_error("file has no registered identity (its unit is not Ready): " + member.string());
            return FileContentIdentity{sidecar.path, *sidecar.version, sidecar.sha256};
        }
    throw std::logic_error("file is no part of the unit " + unit.name + ": " + member.string());
}

std::string dir_prefix(const std::filesystem::path& dir) {
    std::string prefix = dir.string();
    if (!prefix.empty() && prefix.back() != '/') prefix.push_back('/');
    return prefix;
}

bool under_root_prefixes(const std::vector<std::string>& prefixes, const std::filesystem::path& file) {
    if (prefixes.empty()) return false;
    const auto under = [&](const std::string& path) {
        for (const auto& prefix : prefixes)
            if (path.compare(0, prefix.size(), prefix) == 0) return true;
        return false;
    };
    if (under(file.lexically_normal().string())) return true;
    std::error_code ec;
    const auto real = std::filesystem::weakly_canonical(file, ec);
    return !ec && under(real.string());
}

std::vector<std::string> ModelRegistry::moss_root_prefixes() const {
    // (moss_dirs_ is the configuration's, fixed at construction: no lock)
    std::vector<std::string> out;
    for (const auto& dir : moss_dirs_) {
        std::error_code ec;
        for (std::string prefix : {dir_prefix(dir.lexically_normal()), dir_prefix(std::filesystem::weakly_canonical(dir, ec))}) {
            if (prefix.empty()) continue;
            if (std::find(out.begin(), out.end(), prefix) == out.end()) out.push_back(std::move(prefix));
        }
    }
    return out;
}

bool ModelRegistry::under_moss_root(const std::filesystem::path& file) const {
    return under_root_prefixes(moss_root_prefixes(), file);
}

void ModelRegistry::forget_path(const std::string& path, const std::shared_ptr<ModelEntry>& only) {
    std::shared_ptr<ModelEntry> e;
    bool owned_name = false;
    std::vector<ModelReady> promoted;
    {
        std::unique_lock lk(mu_);
        auto it = by_path_.find(path);
        if (it == by_path_.end() || (only && it->second != only)) return;
        e = it->second;
        const auto& names = e->kind == ModelKind::LoRA ? lora_by_lname_ : ckpt_by_lname_;
        const auto owner = names.find(name_key(*e));
        owned_name = owner != names.end() && owner->second == e;
        by_path_.erase(it);
        // IDENTITY-CHECKED erases: two files can share a name or a hash
        // (a copy, a rename mid-scan), and dropping the index row for a
        // different, still-live entry un-indexed a model that was there.
        withdraw_name_locked(true, name_key(*e), e, promoted);
        withdraw_name_locked(false, name_key(*e), e, promoted);
        if (!e->sha256.empty())      erase_index_if(by_sha256_, hash_key(*e, e->sha256), e);
        if (!e->sha256_data.empty()) erase_index_if(by_sha256_data_, hash_key(*e, e->sha256_data), e);
    }
    // (no embedding comes here: every event under a side root is a walk of it, which tells their list)
    if (owned_name) {
        if (EventBus* bus = bus_.load(std::memory_order_acquire))
            bus->publish(ModelRemoved{std::string{}, std::string{}, e->name, e->ns});
    }
    publish_name_promotions(promoted);
    spdlog::info("registry: live removal '{}' ({})", e->name, path);
    // A removal never enters the hash queue, so it would not otherwise reach
    // the drain point that refreshes the per-GPU model gates — a deleted
    // model would stay in an expanded allow_models set until restart. Not
    // before discovery is complete: the walk's own settle makes them then.
    if (discovery_complete()) fire_inventory_settled();
}

Adoption ModelRegistry::adopt_written(const std::filesystem::path& file, const SafetensorsHashes& hashes) {
    const std::string spelled = file.string();
    // (the root by visibility_of's rule, either spelling, and the file registered under the same one)
    const auto dir = std::find_if(lora_dirs_.begin(), lora_dirs_.end(), [&](const std::filesystem::path& d) {
        for (const auto& prefix : {dir_prefix(d), dir_prefix(d.lexically_normal())})
            if (!prefix.empty() && spelled.compare(0, prefix.size(), prefix) == 0) return true;
        return false;
    });
    std::error_code rec;
    if (dir == lora_dirs_.end()) {
        // (not removed: a path outside every LoRA directory is no place this registry answers for; a
        // configuration fault, as a private LoRA root under none)
        spdlog::error("registry: {} was written by this burrow outside every LoRA directory: not registered "
                      "(configuration: every place a LoRA is written must be under a LoRA directory)", spelled);
        return Adoption::Refused;
    }
    const auto entry = [&]() -> std::shared_ptr<ModelEntry> {
        std::shared_lock lock(mu_);
        const auto it = by_path_.find(spelled);
        return it == by_path_.end() ? nullptr : it->second;
    };
    // A VERDICT OF THESE BYTES ONLY (an entry of another version is of another file: a writer's under
    // the same name, or the file this name had before, whose removal the watcher has not seen yet).
    // Ready as a LoRA with these bytes' hash: what the burrow may say is saved. Ready as anything else,
    // or failed with a defect of these bytes: never a LoRA. A read that failed with no defect is retried
    // by the sweep. Anything else: still being read.
    const auto ours = [&](const std::optional<FileVersion>& v) {
        return v && same_written_bytes(*v, hashes.file_version);
    };
    const auto outcome = [&](const ModelEntry& e) {
        if (e.status == HashStatus::Ready && ours(e.file_version))
            return e.kind == ModelKind::LoRA && e.sha256 == hashes.sha256_full ? Adoption::Ready
                 : e.kind == ModelKind::LoRA ? Adoption::Reading
                 : Adoption::Refused;
        if (e.status == HashStatus::Failed && ours(e.defect_version)) return Adoption::Refused;
        return Adoption::Reading;
    };
    // Refused: removed here, and the entry with it (not left for the watcher: no other kind may be seen at
    // this place meanwhile). The caller only answers.
    // (a file that cannot be removed stays registered as what it is, and said: never a registry that
    // denies a file on disk)
    const auto refuse = [&](const std::shared_ptr<ModelEntry>& e, std::string_view why) {
        if (!std::filesystem::remove(file, rec) && rec) {
            spdlog::error("registry: {} written by this burrow is refused ({}), and could not be removed ({}): "
                          "it stays, registered as what it is", spelled, why, rec.message());
            return Adoption::Refused;
        }
        spdlog::warn("registry: {} written by this burrow is refused ({}): removed", spelled, why);
        if (e) forget_path(spelled, e);
        return Adoption::Refused;
    };
    auto e = entry();
    // (an entry of another file, the one the path had before, while the file on disk is these bytes: the
    // watcher has not seen the change yet; the stale entry is dropped and these bytes registered now)
    // (the entry's versions are read under the lock: its writers hold it)
    const auto of_another_file = [&]() {
        std::shared_lock lock(mu_);
        return !ours(e->file_version) && !ours(e->defect_version);
    };
    if (e && of_another_file()) {
        if (const auto now = FileVersion::read(file); now && same_written_bytes(*now, hashes.file_version)) {
            forget_path(spelled, e);
            e = entry();
        }
    }
    if (!e) {
        scan_file(*dir, false, ModelKind::LoRA, /*only_new=*/false, file, file.stem().string(), {}, &hashes);
        e = entry();
        // (not registered: refused when the place is none a file may have; else a stat that failed, and
        // the watcher registers it)
        if (!e) return admitted_namespace(file) ? Adoption::Reading : refuse(nullptr, "no place a LoRA may have");
    }
    {
        // (found by the watcher first, still waiting for a hasher: it takes these hashes too)
        std::unique_lock lock(mu_);
        const auto it = by_path_.find(spelled);
        if (it == by_path_.end() || it->second != e) return Adoption::Reading;   // (replaced meanwhile)
        if (e->status == HashStatus::Ready || e->status == HashStatus::Failed) {
            const auto adoption = outcome(*e);
            if (adoption != Adoption::Refused) return adoption;
            lock.unlock();
            return refuse(e, "its bytes are no LoRA");
        }
        // (another writer's file under the same name, as two uploads of one private LoRA: not these
        // bytes, so not this caller's to vouch for; its own adoption or a hasher makes it Ready)
        if (e->status != HashStatus::Pending || !e->file_version ||
            !same_written_bytes(*e->file_version, hashes.file_version))
            return Adoption::Reading;
        e->sha256 = hashes.sha256_full;
        e->sha256_data = hashes.sha256_data;
    }
    process_entry(e);   // (the header read and the classification; a queued copy of it is a no-op later)
    auto adoption = Adoption::Reading;
    {
        std::shared_lock lock(mu_);
        const auto it = by_path_.find(spelled);
        if (it != by_path_.end() && it->second == e) adoption = outcome(*e);
    }
    if (adoption == Adoption::Refused) return refuse(e, "its bytes are no LoRA");
    // A file read here never reaches a hash queue's drain, where the per-card model gates are made again
    // (an allow list of the loras group names it only then): made again now, as a removal does. Not
    // before discovery is complete: the walk's own settle makes them then.
    if (adoption == Adoption::Ready && discovery_complete()) fire_inventory_settled(InventoryChange::LoraAdopted);
    return adoption;
}

ReadySnapshot ModelRegistry::ready_snapshot(const Viewer& viewer) const {
    ReadySnapshot out;
    out.moss_roots = moss_root_prefixes();
    std::set<std::string> private_hashes, private_names;
    {
        std::shared_lock lock(mu_);
        for (const auto& [path, e] : by_path_) {
            if (e->kind == ModelKind::Embedding) continue;   // (embeddings())
            if (e->kind == ModelKind::LoRA) {
                // (the catalogue's are taken below, from the names; a private one is in no listing)
                if (e->status == HashStatus::Ready && !e->sha256.empty() && is_private_lora(e->path) &&
                    viewer.sees(e->ns)) {
                    private_hashes.insert(e->sha256);
                    private_names.insert(e->name);
                }
                // A LoRA-kind file that is a family's PART (an adapter under a family's directory,
                // or any file the configuration names) is asked for by its path like any part.
                // (the LoRA directories as visibility_of knows them, either spelling)
                const bool library = std::any_of(visibility_roots_.begin(), visibility_roots_.end(),
                    [&](const VisibilityRoot& root) {
                        return root.lora && path.compare(0, root.prefix.size(), root.prefix) == 0;
                    });
                if (library && !named_paths_.count(path)) continue;
            }
            if (e->status == HashStatus::Ready) out.files.push_back(*e);
            else out.unready.push_back({path, e->kind, e->status, e->defect_version.has_value()});
        }
        out.loras.reserve(lora_by_lname_.size());
        for (const auto& [name, e] : lora_by_lname_) {
            if (e->status != HashStatus::Ready || is_private_lora(e->path)) continue;
            if (!viewer.sees(e->ns) || shadowed_locked(*e, viewer)) continue;
            out.loras.push_back(ModelIdentity{e->name, e->sha256, e->lora_arch, e->kind, e->sdxl_v_pred,
                                              e->sdxl_ztsnr});
        }
    }
    std::sort(out.files.begin(), out.files.end(),
              [](const ModelEntry& a, const ModelEntry& b) { return a.path.native() < b.path.native(); });
    std::sort(out.unready.begin(), out.unready.end(),
              [](const ReadySnapshot::Unready& a, const ReadySnapshot::Unready& b) { return a.path < b.path; });
    std::sort(out.loras.begin(), out.loras.end(),
              [](const ModelIdentity& a, const ModelIdentity& b) { return a.name < b.name; });
    out.private_lora_hashes.assign(private_hashes.begin(), private_hashes.end());
    out.private_lora_names.assign(private_names.begin(), private_names.end());
    return out;
}

namespace {
const ReadySnapshot::Unready* unready_at(const ReadySnapshot& snapshot, const std::filesystem::path& path) {
    const auto& key = path.native();
    const auto it = std::lower_bound(snapshot.unready.begin(), snapshot.unready.end(), key,
        [](const ReadySnapshot::Unready& entry, const std::string& wanted) { return entry.path < wanted; });
    return it != snapshot.unready.end() && it->path == key ? &*it : nullptr;
}
}  // namespace

std::optional<ModelEntry> ReadySnapshot::ready_file(const std::filesystem::path& path) const {
    const auto& key = path.native();
    const auto it = std::lower_bound(files.begin(), files.end(), key,
        [](const ModelEntry& entry, const std::string& wanted) { return entry.path.native() < wanted; });
    if (it == files.end() || it->path.native() != key) return std::nullopt;
    return *it;
}

bool ReadySnapshot::known_file(const std::filesystem::path& path) const {
    if (ready_file(path)) return true;
    const auto* entry = unready_at(*this, path);
    return entry && entry->status != HashStatus::Failed;
}

bool ReadySnapshot::read_failed_file(const std::filesystem::path& path) const {
    const auto* entry = unready_at(*this, path);
    return entry && entry->status == HashStatus::Failed && !entry->defect;
}

std::optional<ModelEntry> ReadySnapshot::first_ready(ModelKind kind, ReadyPick pick) const {
    const ModelEntry* best = nullptr;
    for (const auto& e : files) {
        if (e.kind != kind || under_root_prefixes(moss_roots, e.path)) continue;
        if (!best || ready_pick_prefers(e, *best, pick)) best = &e;
    }
    return best ? std::optional<ModelEntry>{*best} : std::nullopt;
}

bool ReadySnapshot::reading_files(ModelKind kind) const {
    for (const auto& e : unready) {
        if (e.status == HashStatus::Rereading && e.kind == kind) return true;
        if ((e.status == HashStatus::Pending || e.status == HashStatus::Hashing) &&
            (e.kind == kind || e.kind == ModelKind::Unknown))
            return true;
    }
    return false;
}

std::optional<ModelEntry> ModelRegistry::first_ready(ModelKind kind, ReadyPick pick) const {
    std::shared_lock lock(mu_);
    const ModelEntry* best = nullptr;
    const auto moss_roots = moss_root_prefixes();
    for (const auto& [path, e] : by_path_) {
        if (e->kind != kind || e->status != HashStatus::Ready || under_root_prefixes(moss_roots, e->path)) continue;
        if (!best || ready_pick_prefers(*e, *best, pick)) best = e.get();   // (by_path_ has no order of its own)
    }
    return best ? std::optional<ModelEntry>{*best} : std::nullopt;
}

}  // namespace foxburrow
