#pragma once

#include "foxburrow/ascii_case.hpp"
#include "foxburrow/checksum.hpp"
#include "foxburrow/content_digest.hpp"
#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/fp_cache.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/versioned_file_cache.hpp"

#include <nlohmann/json_fwd.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <functional>
#include <optional>
#include <iterator>
#include <map>
#include <shared_mutex>
#include <cctype>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include <pthread.h>

namespace foxburrow {

// Whether a file's sha256 is the one a client asked for (owner, 2026-11-24:
// a job never runs on a model other than the one chosen). Hex, any case; an
// empty request asks for no particular file.
inline bool sha256_is_requested(std::string_view requested, std::string_view file) {
    return requested.empty() || ascii_iequals(requested, file);
}

// A FAIR (FIFO) reader-writer mutex for the registry lock. Neither readers nor
// writers are preferred: every lock request takes a monotonically-increasing
// ticket and is served strictly in arrival order, so neither side can starve
// the other. This matters in both directions:
//   - reader-preferring (glibc default) starves the hasher's writes under
//     sustained generation — newly detected models never hash;
//   - writer-preferring starves generation's reads under a write storm — e.g.
//     a fresh server hashing 18k LoRAs stalls every find_checkpoint for tens
//     of seconds.
// FIFO fairness bounds the wait on both sides. Consecutive readers still run
// concurrently: when a reader's ticket is served it admits itself and
// immediately releases the next ticket, so a run of reader tickets shares the
// lock; a writer ticket waits for in-flight readers to drain, runs exclusively,
// then releases the next ticket. Satisfies the SharedMutex named requirements
// so the existing std::shared_lock / std::unique_lock call sites are unchanged.
// NOTE: non-recursive — a thread must not re-acquire while holding (it would
// deadlock behind its own later ticket). The registry never nests mu_.
class FairSharedMutex {
public:
    FairSharedMutex() = default;
    FairSharedMutex(const FairSharedMutex&) = delete;
    FairSharedMutex& operator=(const FairSharedMutex&) = delete;

    void lock() {                                  // exclusive (writer)
        std::unique_lock<std::mutex> lk(m_);
        const std::uint64_t my = next_ticket_++;
        cv_.wait(lk, [&] { return my == serving_ && readers_ == 0 && !writer_; });
        writer_ = true;
    }
    bool try_lock() {
        std::lock_guard<std::mutex> lk(m_);
        if (next_ticket_ != serving_ || readers_ != 0 || writer_) return false;
        ++next_ticket_; writer_ = true; return true;
    }
    void unlock() {
        { std::lock_guard<std::mutex> lk(m_); writer_ = false; ++serving_; }
        cv_.notify_all();
    }

    void lock_shared() {                           // shared (reader)
        std::unique_lock<std::mutex> lk(m_);
        const std::uint64_t my = next_ticket_++;
        cv_.wait(lk, [&] { return my == serving_ && !writer_; });
        ++serving_;            // admit; let the next ticket proceed (readers cascade)
        ++readers_;
        lk.unlock();
        cv_.notify_all();
    }
    bool try_lock_shared() {
        std::unique_lock<std::mutex> lk(m_);
        if (next_ticket_ != serving_ || writer_) return false;
        ++next_ticket_; ++serving_; ++readers_;
        lk.unlock(); cv_.notify_all(); return true;
    }
    void unlock_shared() {
        bool last;
        { std::lock_guard<std::mutex> lk(m_); last = (--readers_ == 0); }
        if (last) cv_.notify_all();
    }

private:
    std::mutex              m_;
    std::condition_variable cv_;
    std::uint64_t           next_ticket_ = 0;   // next ticket to hand out
    std::uint64_t           serving_     = 0;   // ticket currently admitted
    std::uint64_t           readers_     = 0;   // in-flight shared holders
    bool                    writer_      = false;
};

enum class ModelKind {
    Unknown,
    SDXLCheckpoint,
    SD15Checkpoint,
    LoRA,
    // Z-Image split files (one per family component):
    ZImageDiT,         // diffusion transformer (3840-d S3-DiT)
    ZImageVAE,         // Flux AutoencoderKL (16 latent channels)
    ZImageTextEncoder, // Qwen3-4B
    // FLUX.2 klein split files:
    Flux2DiT,          // rectified-flow DiT (Klein 9B/4B; in_channels=128)
    Flux2VAE,          // BFL AutoEncoder (z_channels=32 + BN normalize)
    Flux2TextEncoder,  // Qwen3-8B (hidden=4096, layers=36)
    // Anima (Cosmos-Predict2-2B) split files:
    AnimaDiT,          // MiniTrainDIT + llm_adapter (model.diffusion_model.* or net.*, has llm_adapter.*)
    AnimaVAE,          // Qwen-Image VAE (= Wan 2.1; conv1/conv2 + encoder/decoder, 16-ch)
    AnimaTextEncoder,  // Qwen3-0.6B (hidden=1024, layers=28)
    // WanDiT / WanVAE / WanTextEncoder are REMOVED with the family (plan 0.7).
    // The classifier still RECOGNISES all three -- it has to, or a Wan 2.2 VAE
    // is mistaken for the Anima one it shares a root topology with -- and
    // returns Unknown for them, so the files are declined rather than offered.
    LtxDiT,            // LTX-2.3 DiT (transformer_blocks.N.* + patchify_proj, dim 4096)
    LtxTAE,            // TAEHV tiny video autoencoder (128 latent ch, encoder.N/decoder.N)
    LtxTextEncoder,    // Gemma 3 12B (48 layers, hidden 3840, embedded spiece_model)
    LtxTextProjection, // 49-state aggregation -> 4096 (text_embedding_projection.*)
    // MiniMax-H3 fl2va split files.
    H3DiT,             // packed audio+video DiT (final_layer.audio_out.*)
    H3TextEncoder,     // Qwen3-VL-32B truncated to 50 layers (visual.deepstack_merger_list.*)
    H3VideoVAE,        // 3D CNN encoder + ViT3D decoder (decoder.register_tokens)
    H3AudioVAE,        // BigVGAN 32 kHz stereo vocoder (SnakeBeta alpha/beta)
    // MOSS-Image. Its VAE is the FLUX.2 autoencoder (Flux2VAE); the bundle
    // names it from [moss], so it needs no kind of its own.
    MossDiT,           // 5B single-stream DiT (shared_block_modulation + layers.N.proj.*)
    MossTextEncoder,   // Qwen3.5 (model.language_model.* with Gated DeltaNet layers)
    // SIDE KINDS: files a job uses that are no family's checkpoint or part. Their kind is the ROLE of
    // the root they were found under (RootRole), not a header's finding; each is one UNIT: a weight
    // file, named by the unit, with the sidecar files its loader reads beside it (ModelEntry::sidecars).
    Upscaler,          // <root>/<name>.pth|.pt|.safetensors
    Tagger,            // <root>/<name>/model.safetensors + tags.json (PILOT2), <root>/<name>/<one>.safetensors
                       // (JTP-3), or <root>/<name>.safetensors + <root>/tags.json
    BgRemover,         // <root>/<name>/model.safetensors
    VisionEmbedder,    // <root>/<name>/model.safetensors, not a Qwen3's directory
    TextEmbedder,      // <root>/<name>/model.safetensors + tokenizer.json, a text embedder's directory
    StandaloneVAE,     // <root>/<name>.safetensors
    Embedding,         // any .safetensors under the root that is a prompt embedding (prompt_embeddings.hpp)
    NamedFile,         // one file the configuration names by path, outside every directory root
};
inline bool side_kind(ModelKind k) {
    return k == ModelKind::Upscaler || k == ModelKind::Tagger || k == ModelKind::BgRemover ||
           k == ModelKind::VisionEmbedder || k == ModelKind::TextEmbedder || k == ModelKind::StandaloneVAE ||
           k == ModelKind::Embedding || k == ModelKind::NamedFile;
}

// Map a ModelKind to its top-level family.
inline ModelFamily family_of(ModelKind k) {
    switch (k) {
        case ModelKind::SDXLCheckpoint:    return ModelFamily::SDXL;
        case ModelKind::SD15Checkpoint:    return ModelFamily::SD15;
        case ModelKind::ZImageDiT:
        case ModelKind::ZImageVAE:
        case ModelKind::ZImageTextEncoder: return ModelFamily::ZImage;
        case ModelKind::Flux2DiT:
        case ModelKind::Flux2VAE:
        case ModelKind::Flux2TextEncoder:  return ModelFamily::Flux2;
        case ModelKind::AnimaDiT:
        case ModelKind::AnimaVAE:
        case ModelKind::AnimaTextEncoder:  return ModelFamily::Anima;
        case ModelKind::LtxDiT:
        case ModelKind::LtxTAE:
        case ModelKind::LtxTextEncoder:
        case ModelKind::LtxTextProjection: return ModelFamily::LTX;
        case ModelKind::H3DiT:
        case ModelKind::H3TextEncoder:
        case ModelKind::H3VideoVAE:
        case ModelKind::H3AudioVAE:        return ModelFamily::MinimaxH3;
        case ModelKind::MossDiT:
        case ModelKind::MossTextEncoder:   return ModelFamily::Moss;
        case ModelKind::LoRA:
        case ModelKind::Unknown:
        default:                            return ModelFamily::Unknown;
    }
}

enum class HashStatus {
    Pending,    // discovered, not yet queued or in flight
    Hashing,    // worker thread is computing sha256
    Rereading,  // hashed; its cached classification is an older classifier's and its header waits to be
                // read by this one. NOT ready: to everything outside the registry's own intake the file
                // does not exist until it is (plan Tier 3, E1)
    Ready,      // sha256 known + safetensors header parsed
    Failed,     // unreadable or bad format
};

// Result of an in-place LoRA rename (see ModelRegistry::rename_lora_by_stem).
enum class RenameResult {
    Ok,             // renamed + re-keyed in place
    SourceMissing,  // no LoRA with old_stem
    NotReady,       // entry exists but is still hashing / failed (don't touch)
    DestExists,     // a LoRA (or on-disk file) already uses new_stem — no clobber
    DiskError,      // std::filesystem::rename failed (e.g. EXDEV cross-device)
};

// THE revision of the classifier: raised with every change to what classify()
// makes of a file. One constant: the classification cache writes it with each
// row (`cv`, as text) and reads a row of another revision as stale; a welcome
// sends it (`classifier_revision`) and a bot asks the burrow with the highest
// one about a header. Compared as a number.
// (The history of the earlier revisions is with classify(), model_registry.cpp.)
//   12 a LoRA is reported as the architecture a test FINDS in it, by module
//      names and widths, including architectures with no pipeline here (Flux.1,
//      Flux.2, Qwen, Wan, SD 2, SD 3, Hunyuan, HiDream, ...); there is no SDXL
//      default any more; a kohya-spelled Z-Image LoRA is a Z-Image one.
//   13 the same. (12 was written into glucose's cache on 2026-12-14 by a build
//      that was never committed and meant something else by it: files
//      "declined" as Unknown, an arch_found mark. A row of 12 is read again
//      like any older row.)
//   14 Hunyuan Video in diffusers' spelling is told from Flux.1 by its block
//      counts (it was Flux.1, and its joint blocks alone Qwen).
//   15 more than forty single blocks is Flux.2 (Dev's 48), whose LoKr has no
//      width to be told by (it was Hunyuan Video, by the count rule of 14).
//   16 a MOSS DiT's baked step count (its header's foxburrow_moss_steps) is
//      read with its classification and kept with it (ModelEntry::moss_steps,
//      the row's `moss_steps`; not part of a classify call's answer): no
//      listing reads a header for it.
//   17 a classify call's answer for a LoRA says whether its modules fit
//      together (`structure_error`, lora_structure.hpp): the mark a bot asks
//      an upload's header of. What a file on disk is called is unchanged.
//
// THE TABLE is the one place a revision is written. Each row says which cached rows that revision's change
// reads again; a cached row stands, its header unread, when no later change reads it again. Raising the
// revision is appending one row whose test names what changed.
struct CachedRowFacts {
    int revision = 0;             // the row's `cv` (0: none, or not a number)
    bool unknown = false;         // cached as Unknown
    bool lora = false;            // cached as a LoRA
    bool lora_anima = false;      //   ... of arch anima
    bool lora_zimage = false;     //   ... of arch zimage
    bool moss_dit = false;        // cached as a MOSS DiT
    bool under_moss_dir = false;  // in a configured [dirs] moss, or under a directory named "moss"
};
struct ClassifierRevisionChange { int revision; bool (*rereads)(const CachedRowFacts&); };
inline constexpr ClassifierRevisionChange kClassifierRevisionChanges[] = {
    // 9: a LoRA that 8 called anima may be an H3 one.
    {9,  [](const CachedRowFacts& f) { return f.lora_anima; }},
    // 10: MOSS is recognised. Before it a MOSS file was Unknown, a Z-Image LoRA, or (kohya-spelled, or a
    // ComfyUI-prefixed DiT) an SDXL one, caught where MOSS files live; MossDiT's rule changed under 9.
    {10, [](const CachedRowFacts& f) { return f.unknown || f.lora_zimage || f.moss_dit || f.under_moss_dir; }},
    {11, [](const CachedRowFacts& f) { return f.unknown; }},
    // 13: a LoRA is the architecture a test finds in it, with no default: every LoRA row, every Unknown
    // row (files the old tests declined), and every row of 12 (an uncommitted build's, which meant
    // something else by it).
    {13, [](const CachedRowFacts& f) { return f.unknown || f.lora || f.revision == 12; }},
    // 14, 15: only what a LoRA is found to be changed.
    {14, [](const CachedRowFacts& f) { return f.unknown || f.lora; }},
    {15, [](const CachedRowFacts& f) { return f.unknown || f.lora; }},
    // 16: a MOSS DiT's row carries its baked step count.
    {16, [](const CachedRowFacts& f) { return f.moss_dit; }},
    // 17: only the classify call's answer gained a field; nothing cached is read again.
    {17, [](const CachedRowFacts&) { return false; }},
};
inline constexpr int kClassifierRevision = std::end(kClassifierRevisionChanges)[-1].revision;
// (rows older than this are read again whatever they hold)
inline constexpr int kOldestStandingRevision = 8;
// Whether a cached row's classification is what this build would make of the file.
constexpr bool classification_stands(const CachedRowFacts& f) {
    if (f.revision < kOldestStandingRevision || f.revision > kClassifierRevision) return false;
    for (const auto& change : kClassifierRevisionChanges)
        if (change.revision > f.revision && change.rereads(f)) return false;
    return true;
}

// What the classifier makes of a safetensors header: the kind of file, a
// checkpoint's prediction markers, and a LoRA's architecture. ONE set of
// fields: a ModelEntry is one of these (it derives from it), classify() writes
// it, and the answer to a classify call is it.
struct Classification {
    ModelKind kind = ModelKind::Unknown;

    // SDXL checkpoint markers (forge style):
    bool sdxl_v_pred = false;
    bool sdxl_ztsnr  = false;

    // The architecture a LoRA is for, found in its tensors' names and widths
    // by a test of the classifier's. Unset for a file that is no LoRA, and for
    // a LoRA no test knows: there is NO default. Unset is written to the
    // classification cache as the empty string and left out of the wire, and
    // means "every architecture" to nothing.
    std::optional<ModelFamily> lora_arch;
};

// One file in the model registry. Lookup by `name` (file basename without
// .safetensors extension) or by `path`. Status transitions: Pending → Hashing
// → Ready (or Failed). State is mutable behind the registry mutex.
// A file a unit's loader reads beside its weight file (a tagger's tags.json, a text embedder's tokenizer):
// part of what the unit IS, so hashed with it, and a change to it makes the unit another one.
struct Sidecar {
    std::filesystem::path path;
    std::optional<FileVersion> version;
    std::string sha256;
};

// What a configured directory holds: how it is walked, and the kind of a file no header can name (the
// side kinds).
enum class RootRole {
    Checkpoints, ZImage, Flux2, Anima, Ltx, H3, Moss,           // walked whole; each .safetensors classified
    Upscalers, Taggers, BgRemovers, Embedders, Vaes,            // units of a side kind
    Embeddings,                                                 // units too: one a file, known by its sha256
    Files,                                                      // the root IS one file (a part named by path)
    Loras,                                                      // walked whole, last: the bulk of the tree
};
inline bool side_role(RootRole r) {
    return r == RootRole::Upscalers || r == RootRole::Taggers || r == RootRole::BgRemovers ||
           r == RootRole::Embedders || r == RootRole::Vaes || r == RootRole::Embeddings ||
           r == RootRole::Files;
}
// The side roots walked before ModelRegistry::start() returns: those whose units decide what the caller
// builds at once. (Not the embeddings, a thousand files nothing is built from, nor the parts named by
// path.)
inline bool walked_at_start(RootRole r) {
    return side_role(r) && r != RootRole::Embeddings && r != RootRole::Files;
}
// Whether a side root of this role is what registers units of this kind (and so what may drop them).
inline bool role_makes(RootRole r, ModelKind k) {
    switch (r) {
        case RootRole::Upscalers: return k == ModelKind::Upscaler;
        case RootRole::Taggers: return k == ModelKind::Tagger;
        case RootRole::BgRemovers: return k == ModelKind::BgRemover;
        case RootRole::Embedders: return k == ModelKind::VisionEmbedder || k == ModelKind::TextEmbedder;
        case RootRole::Vaes: return k == ModelKind::StandaloneVAE;
        case RootRole::Embeddings: return k == ModelKind::Embedding;
        case RootRole::Files: return k == ModelKind::NamedFile;
        default: return false;
    }
}
struct RegistryRoot {
    std::filesystem::path path;
    RootRole role;
};

// NAMESPACES (plan Tier 3 C3). Under a LoRA directory or the embeddings directory, `<dir>/ns/<name>/...`
// is namespace <name>; everything else is the default namespace (empty), which every client sees. A
// client declares its namespace (X-Foxburrow-Namespace) and sees the default and its own, its own first
// for a name both have. An administrative separation (the test bot's files never reach the prod bot's
// lists), not a security boundary.
inline constexpr const char* kNamespaceDirName = "ns";
// A namespace's name: [a-z0-9_-]{1,32}.
bool valid_namespace(std::string_view ns);
// THE key of every name and hash index: the key alone in the default namespace, "<ns>/<key>" in
// another ('/' is in no file stem and no digest), so two namespaces never compete for one.
std::string index_key(std::string_view ns, std::string_view key);
// Where a namespace's files go under one of the directories: the directory itself for the default.
std::filesystem::path namespace_dir(const std::filesystem::path& dir, std::string_view ns);
// Where a namespace's private LoRAs go under a LoRA directory: <namespace_dir>/private.
std::filesystem::path private_lora_dir_of(const std::filesystem::path& lora_dir, std::string_view ns);

// WHO ASKS: a client of namespace `ns` sees the default namespace and its own; `every` sees every
// namespace (the card gates, which govern every file); `own_only` its own alone (a delete never
// reaches another namespace's files, the default's included, from a namespaced client).
struct Viewer {
    std::string ns;
    bool every = false;
    bool own_only = false;
    bool sees(std::string_view file_ns) const {
        return every || file_ns == ns || (!own_only && file_ns.empty());
    }
    static Viewer of(std::string ns) { Viewer v; v.ns = std::move(ns); return v; }
    static Viewer all() { Viewer v; v.every = true; return v; }
    static Viewer own(std::string ns) { Viewer v; v.ns = std::move(ns); v.own_only = true; return v; }
};

// What a settle callback is told moved (ModelRegistry::set_on_inventory_settled).
enum class InventoryChange {
    Settled,       // the discovery walk, a hash drain, a sweep, a removal
    LoraAdopted,   // one LoRA this burrow wrote, Ready by adopt_written
};

// What adopt_written made of a file this burrow wrote.
enum class Adoption {
    Ready,     // a Ready LoRA with these bytes' hash
    Reading,   // being read (a hasher, another writer's file, a read that failed and is retried, an entry of
               // a file this name had before): the inventory says when it is ready
    Refused,   // these bytes are no LoRA (classified as another kind or as none, or defective), or the place
               // is none a LoRA may have: the file is removed and was never this burrow's
};

// What the file now at a path is to a writer of one LoRA (ModelRegistry::lora_verdict): judged only by an
// entry of THOSE bytes (an entry of a file the path had before says nothing of the file there now).
enum class LoraVerdict {
    Ready,     // Ready as a LoRA with the asked hash
    Never,     // will never be that LoRA: Ready as another kind or another hash, or failed with a defect of
               // these bytes
    Unreadable,  // these bytes could not be read here (Failed with no defect: withdrawn, or a read that failed;
                 // tried again by the sweep and, if withdrawn, when it opens again)
    Pending,   // anything else: being read, an entry of another file, no entry, no file
};

// Where a path is visible: its namespace, whether it is a private LoRA, and whether its place is one
// a file may have at all (a directory under ns/ that is no valid name, or a file directly in ns/, is
// refused: not registered).
struct Visibility {
    std::string ns;
    bool is_private = false;
    bool valid = true;
};

struct ModelEntry : Classification {
    std::filesystem::path path;
    std::string name;                       // basename without .safetensors
    // The namespace the file is visible in (ModelRegistry::visibility_of): empty for the default, which
    // every client sees; a name for a file under <LoRA or embeddings dir>/ns/<name>/.
    std::string ns;
    std::uintmax_t size_bytes = 0;
    std::int64_t mtime_ns = 0;
    std::optional<FileVersion> file_version;  // invalidates cached full hashes
    std::uint64_t hash_attempt = 0;           // worker ownership, guarded by registry mutex

    HashStatus status = HashStatus::Pending;
    // The UTC day number a job last used the file (the cache row's `lu`; 0: never seen used). It orders
    // the files read again after a classifier change: the ones in use come back first.
    std::int32_t last_use_day = 0;
    // A side unit's sidecar files (empty for every other entry).
    std::vector<Sidecar> sidecars;
    // The classifier revision the classification above was made under (the
    // classification cache's `cv`): this build's, or an older one's for an
    // entry that is Rereading.
    int classification_revision = kClassifierRevision;

    // A1111/Forge-compatible fingerprints. Both empty until Ready.
    //   sha256       full-file SHA-256 (A1111 `cache.json` "sha256" / UI hash;
    //                short hash = first 10 hex chars).
    //   sha256_data  safetensors data-section SHA-256 (kohya/AddNet/civitai
    //                AutoV2). Stable across `__metadata__` edits.
    //                Only populated for safetensors files.
    std::string sha256;
    std::string sha256_data;

    // A MOSS DiT's fixed step count: of a file with its distillation baked in (tools/moss_bake_lora.py)
    // the count its header names (foxburrow_moss_steps, 1..64), read when the file is classified and
    // kept in its cache row; 0 for a plain DiT. Such a file runs that many steps at CFG 1 with Euler in
    // every pass, whatever the request asks. (The run-time distilled variant offered beside a plain
    // file is a copy of its entry with the variant's count.) Advertised as the checkpoint's "steps".
    int moss_steps = 0;

    // Set on a Failed entry whose own bytes proved it corrupt, at the file
    // version that failed; the sweep skips it until the file changes.
    std::optional<FileVersion> defect_version;
};

// Identity-only projection of a ModelEntry — precisely the fields the SLIM
// wire contract serializes (see entry_fill_identity). Listing paths that feed
// the wire copy these instead of whole ModelEntry objects, so an inventory
// push moves name+hash and nothing else.
struct ModelIdentity {
    std::string name;
    std::string sha256;
    std::optional<ModelFamily> lora_arch;   // (of a Ready entry: this classifier's finding)
    ModelKind kind = ModelKind::Unknown;
    bool sdxl_v_pred = false;
    bool sdxl_ztsnr  = false;
};

// The kinds that are a family's checkpoint: the file a job of the family is
// given by name. THE list (model_kind_word below and the registry's name
// lists both read it).
inline bool checkpoint_kind(ModelKind kind) {
    return kind == ModelKind::SDXLCheckpoint || kind == ModelKind::SD15Checkpoint ||
           kind == ModelKind::ZImageDiT || kind == ModelKind::Flux2DiT ||
           kind == ModelKind::AnimaDiT || kind == ModelKind::LtxDiT ||
           kind == ModelKind::H3DiT || kind == ModelKind::MossDiT;
}

// A file's `kind` as it is said to a client (an inventory entry, the answer to
// a classify call): the family's word for a family's checkpoint, "lora" for a
// LoRA, and "unknown" for everything else (a family's other component files
// included).
inline std::string model_kind_word(ModelKind k) {
    if (checkpoint_kind(k)) return std::string(family_to_string(family_of(k)));
    return k == ModelKind::LoRA ? "lora" : "unknown";
}

// The registry's own classifier, for a header that is not a file here (the
// classify call, and the lora_classify tool). It reads the header and nothing
// else, so its answer is what the registry makes of the file once it is
// installed. It is NOT the registry's whole acceptance of a file: the tensors'
// offsets against the file's size cannot be checked from a header alone.
// `unknown_reason` is set for a file of the Unknown kind.
Classification classify_safetensors_header(const nlohmann::json& header, std::string& unknown_reason);
// The same for the header's JSON text, parsed and checked under the limits a
// file's header is (parse_safetensors_metadata). Throws std::runtime_error for
// text that is not a safetensors header within those limits.
// A safetensors header's JSON text, parsed as a file's header is (parse_safetensors_metadata); throws when it is
// no header (not an object, or empty).
nlohmann::json parse_safetensors_header_text(std::string_view header_json);
// The same for a file on disk, read by the registry's own header reader. Throws
// std::runtime_error for a file that cannot be read as a safetensors file.
Classification classify_safetensors_file(const std::filesystem::path& path, std::string& unknown_reason);


// The family a LoRA must be for to go on a job of `job_family`: the job's own, and SDXL's for a family that
// has no LoRAs of its own.
ModelFamily lora_family_for(ModelFamily job_family);
// Why `lora` (asked for as `asked`) cannot go on a job of `job_family`, or nullopt when it can. ONE test for
// intake, which refuses the job with it, and for the resolvers, which meet it only when the file under the
// name was replaced after intake.
std::optional<std::string> lora_family_refusal(const ModelEntry& lora, std::string_view asked,
                                               ModelFamily job_family);

// THE IDENTITY OF A READY FILE, for everything that opens it: its path, the version the registry
// hashed, and that hash. A job's files are Ready entries (intake saw to it), so nothing after
// acceptance hashes a file; an entry that is not Ready has no identity and asking is a defect.
// The second form is a side unit's member: its own file, or one of its sidecars.
FileContentIdentity content_identity(const ModelEntry& entry);
FileContentIdentity content_identity(const ModelEntry& unit, const std::filesystem::path& member);

// Which of several Ready files of one kind a family's part is: the first by path, or the smallest or
// largest where a family ships two precisions of one part. (A tie in size, like First, goes to the
// lower path.) ONE rule, for the registry and for a snapshot of it.
enum class ReadyPick { First, Smallest, Largest };
inline bool ready_pick_prefers(const ModelEntry& e, const ModelEntry& best, ReadyPick pick) {
    const bool better = pick == ReadyPick::First ? false
                      : pick == ReadyPick::Largest ? e.size_bytes > best.size_bytes
                                                   : e.size_bytes < best.size_bytes;
    const bool same = pick == ReadyPick::First || e.size_bytes == best.size_bytes;
    return better || (same && e.path < best.path);
}
// Whether `file` lies under one of `prefixes` (directories, each ending in '/'; a MOSS root's are its
// spelling and where it IS): by the file's spelling, then by where the file is.
bool under_root_prefixes(const std::vector<std::string>& prefixes, const std::filesystem::path& file);
// A DIRECTORY AS A PREFIX of the paths below it: its text with one '/' at the end, as it is given (normalise
// it first for where it is rather than how it is spelled); empty for an empty path. Every prefix test of a
// path against a directory takes its prefix from here.
std::string dir_prefix(const std::filesystem::path& dir);

// WHAT THE PARTS RESOLVER ASKS (resolve_bundle): the registry answers it live, and a snapshot of the
// registry answers it for one moment, so that a whole inventory is decided against one state.
struct ReadyParts {
    virtual ~ReadyParts() = default;
    virtual std::optional<ModelEntry> ready_file(const std::filesystem::path& path) const = 0;
    virtual bool known_file(const std::filesystem::path& path) const = 0;
    virtual bool read_failed_file(const std::filesystem::path& path) const = 0;
    virtual std::optional<ModelEntry> first_ready(ModelKind kind, ReadyPick pick = ReadyPick::First) const = 0;
    virtual bool reading_files(ModelKind kind) const = 0;
};

// ONE MOMENT OF THE REGISTRY, taken in one pass under its lock: every Ready file that is no embedding
// and no LoRA of the LoRA directories (whole entries: a few hundred at most; a LoRA-kind file outside
// those directories, or one the configuration names as a part, IS among them: an adapter is asked for
// by its path), the catalogue LoRAs by identity, the private LoRAs, and what is known but not ready. Every list a burrow sends is built from one of these
// (ready_inventory.hpp).
struct ReadySnapshot final : ReadyParts {
    struct Unready {
        std::string path;
        ModelKind kind = ModelKind::Unknown;
        HashStatus status = HashStatus::Pending;
        bool defect = false;   // (Failed for its own bytes: not a file of this burrow's until it changes)
    };
    std::vector<ModelEntry> files;        // by path
    std::vector<Unready> unready;         // by path; the LoRA directories' files and embeddings are in neither list
    std::vector<ModelIdentity> loras;     // the catalogue's, by name
    std::vector<std::string> private_lora_hashes, private_lora_names;
    std::vector<std::string> moss_roots;  // (under_root_prefixes)

    std::optional<ModelEntry> ready_file(const std::filesystem::path& path) const override;
    bool known_file(const std::filesystem::path& path) const override;
    bool read_failed_file(const std::filesystem::path& path) const override;
    std::optional<ModelEntry> first_ready(ModelKind kind, ReadyPick pick = ReadyPick::First) const override;
    bool reading_files(ModelKind kind) const override;
};

class ModelRegistry : public ReadyParts {
public:
    struct Config {
        // Every directory files are found under, IN THE ORDER THEY ARE WALKED: checkpoints, the other
        // families, the side kinds, LoRAs last. One list for the walk, the watches and the sweep.
        std::vector<RegistryRoot> roots;
        // Every file the configuration names by its path as a family's part, wherever it lies (one in
        // a directory walked whole has no root of its own): a part is asked for by its path whatever
        // it classifies as, a LoRA in the LoRA directory included.
        std::vector<std::filesystem::path> named_files;
        // Which kind an embedder unit's directory is (VisionEmbedder, TextEmbedder, or Unknown for
        // neither): the embedders' own test of the directory, given by whoever owns them.
        std::function<ModelKind(const std::filesystem::path& unit_dir)> embedder_kind;
        // Number of background hasher threads. CPU-bound (~500 MB/s per core).
        int hasher_threads = 4;
        // [dirs] reconcile_minutes — how often to walk the tree and pick up
        // whatever inotify lost. 0 disables it, which means trusting inotify
        // to be lossless; it is not (maltose lost 1,318 LoRAs to one queue
        // overflow). 30 minutes costs one metadata walk and bounds how long a
        // burrow can sit short of models nobody has noticed are gone.
        int reconcile_minutes = 30;
    };

    explicit ModelRegistry(Config cfg);
    ~ModelRegistry();

    ModelRegistry(const ModelRegistry&) = delete;
    ModelRegistry& operator=(const ModelRegistry&) = delete;

    // Attach to the daemon-wide EventBus so the scanner can publish
    // ModelDiscovered / ModelRemoved as files appear or disappear.
    void attach(EventBus& bus);

    // Start scanning + background hashing. Non-blocking. Safe to call once.
    void start();

    // Name lookups are case-insensitive on the stored basename. Returns a copy
    // of the entry, which is READY: a file not hashed and read by this
    // classifier owns no name, so a hit needs no status test and a miss is
    // "unknown" whether the file is absent or only not ready yet.
    std::optional<ModelEntry> find_checkpoint(std::string_view name) const;
    // (`ns`: the asking client's namespace; its own file first, then the default's)
    std::optional<ModelEntry> find_lora(std::string_view name, std::string_view ns = {}) const;
    // A LoRA by its full-file sha256 (64 hex, any case), whatever its file is
    // called. The bot addresses LoRAs this way so a rename, or a burrow that
    // missed one while offline, never changes what a job resolves to.
    std::optional<ModelEntry> find_lora_by_sha256(std::string_view sha256, std::string_view ns = {}) const;

    // Has the background walk finished every tier?
    //
    // Nothing waits on it and no job is bounced by it: a file the walk has not
    // reached is not ready, and a job naming it is refused at intake like any
    // unknown name. Its readers are the gate expansion and the settle replay.
    bool discovery_complete() const { return discovery_done_.load(std::memory_order_acquire); }

    // Configured LoRA directories (scanned + watched). The REST upload handler
    // writes new files into the first (primary) dir. Empty if none configured.
    const std::vector<std::filesystem::path>& lora_dirs() const { return lora_dirs_; }

    // PRIVATE LoRAs: the files under <lora dir>/private (trained LoRAs are
    // installed there). They are hashed and resolved like every other LoRA, so
    // a job uses one as <lora:sha256=HEX:w> and anyone holding the hash may.
    // What sets them apart is that the name listings below leave them out —
    // those listings are what a bot catalogues and shows — and their hashes
    // are advertised on their own instead (private_lora_hashes).
    static constexpr const char* kPrivateLoraDirName = "private";
    // ONE rule for where a path is visible (namespaces, above, and the private directories): cheap
    // enough to ask of every entry in a listing, a prefix test against strings made once (the registry
    // builds every entry's path from the configured directory, so the spelling matches).
    Visibility visibility_of(const std::filesystem::path& file) const;
    bool is_private_lora(const std::filesystem::path& file) const { return visibility_of(file).is_private; }
    // The private LoRAs that are Ready: their hashes (sorted, each once), which
    // is what is advertised, and their names, which only the per-card model
    // gates may use (`loras` in allow_models / deny_models covers them too).
    struct PrivateLoras {
        std::vector<std::string> hashes;
        std::vector<std::string> names;
    };
    PrivateLoras private_loras(const Viewer& viewer = {}) const;
    // The private LoRA file(s) with this full sha256 (lower-case hex) the viewer sees: what a job goes
    // on from, and (Viewer::own) what a request to delete that LoRA removes.
    std::vector<std::filesystem::path> private_lora_files(std::string_view sha256, const Viewer& viewer = {}) const;

    // Rename a LoRA by stem (filename-only, same directory). Keeps the SAME
    // ModelEntry owner and classification hints. A changed file version clears
    // its advertised digest and queues full verification. Re-keys by_path_ +
    // lora_by_lname_, mutates the entry's path/name, and moves the per-dir
    // .fpcache row with complete classification fields.
    //   do_disk_rename=true  → this call performs std::filesystem::rename.
    //   do_disk_rename=false → the file was ALREADY moved out-of-band (a manual
    //                          mv paired by inotify cookie); just re-key.
    // On RenameResult::Ok, a ModelRenamed is published on the bus (if attached)
    // so the WS layer emits a `renamed` inventory_delta — fired exactly once,
    // whether the caller is the WS command or the inotify cookie path.
    // A file that MOVED, by full path, with its identity intact.
    //
    // rename_lora_by_stem cannot express this: it builds the destination as
    // old_path.parent_path() / new_stem, so the directory is structurally
    // fixed and a move BETWEEN directories is inexpressible. Given one, it
    // either refused (the "new" name is already its own) or re-keyed a path
    // that does not exist, leaving the entry advertised with a path pointing
    // at a file that is gone -- jobs then failed at open(). Reorganising 561
    // LoRAs on maltose broke 27 models exactly that way.
    //
    // A destination version different from the one whose bytes were hashed
    // becomes Pending until verified; rename itself changes ctime. Existing
    // Pending/Hashing workers follow their moved owner. Returns false if the old path is not
    // known, in which case the caller should treat the arrival as a new file.
    bool relocate_path(const std::filesystem::path& old_full,
                       const std::filesystem::path& new_full);

    // (`ns`: the namespace the stems are of, the asking client's)
    RenameResult rename_lora_by_stem(std::string_view old_stem,
                                     std::string_view new_stem,
                                     bool do_disk_rename, std::string_view ns = {});

    // Lookup by content fingerprint. Matches, in order: exact full-file
    // `sha256`, exact data-section `sha256_data`, then a >=10-char `sha256`
    // short-hash prefix (A1111 UI hash). Only Ready entries are indexed (the
    // hashes are empty until then), so a hit is always a hashed model. Used by
    // the on-demand metadata detail endpoint.
    std::optional<ModelEntry> find_by_hash(std::string_view hash, std::string_view ns = {}) const;

    // The file's kohya `__metadata__` object as JSON text, read from its
    // header now; empty when it has none or cannot be read. For the detail
    // endpoint, a few files at a time: nothing keeps these blobs any more.
    static std::string read_metadata_json(const std::filesystem::path& path);

    // Read / write an arbitrary persisted extra for a file in its per-directory
    // .fpcache (the same store sha256 / predict live in). Used to persist the
    // §7.6.2 per-component payload hashes so a cold reload / restart reads them
    // instead of recomputing. Keyed by basename within the file's directory.
    //
    // Their names start with kContentExtraPrefix and carry the file's content
    // digest, so they hold for as long as its bytes do. The registry rewrites
    // a row's own fields on a v2 migration, a re-read, a re-hash, a move or a
    // rename; extras under this prefix are kept across that while the sha256
    // is unchanged. Of the other old extras only an Unknown's "why" is kept
    // (by the migration, move and rename); the rest are dropped.
    static constexpr std::string_view kContentExtraPrefix = "fox_pl_full_v2_";
    std::optional<std::string> file_extra(const std::filesystem::path& file,
                                          const std::string& key);
    void set_file_extra(const std::filesystem::path& file,
                        const std::string& key, const std::string& value);

    // Every file of this name (a checkpoint's or LoRA's, any case) or full sha256 that is on disk and NOT yet
    // ready goes to the front of the hash queue. Intake calls it, silently, while it refuses a job that
    // named the file exactly as it refuses a name never seen: the only use made of an entry that is not
    // Ready, and it decides nothing.
    void prioritize_known(std::string_view name_or_sha256, std::string_view ns = {});
    // Intake accepted a job that uses these files today. Recorded in memory here; a hasher thread writes
    // it to each file's cache row (no file is written on the caller's thread).
    void note_used(const std::vector<std::filesystem::path>& files);

    // Move a queued entry to the FRONT of the hash queue. Used by intake
    // to bump a file a refused request named past
    // the rest of the cold-scan backlog. No-op if the entry isn't in the
    // queue (already being hashed, already Ready, or already Failed).
    // Wakes one hasher in case all were idle.
    void prioritize(const std::filesystem::path& path);

    // Status snapshot for /status.
    struct Stats {
        std::size_t total_checkpoints = 0;
        std::size_t ready_checkpoints = 0;
        std::size_t total_loras = 0;
        std::size_t ready_loras = 0;
        std::size_t failed = 0;
    };
    Stats stats() const;

    // The checkpoint a request that names none is given: the first Ready one by name. Chosen ONCE, at
    // intake, and written into the request, so what runs is the file intake checked.
    std::optional<ModelEntry> default_checkpoint() const;
    // Every checkpoint that owns its name (each Ready), by name: a few hundred at most.
    std::vector<ModelEntry> ready_checkpoints() const;

    // The Ready catalogue LoRAs as whole entries, by name (no architecture given: of every one). For
    // the REST lists' ?full=1 view alone: every other list is the inventory's (ready_inventory.hpp),
    // which carries identities.
    std::vector<ModelEntry> list_loras_of_arch(std::optional<ModelFamily> arch, const Viewer& viewer = {}) const;
    // ON DISK, WHATEVER ITS STATE, for the places that ask exactly that (an install, a sync or a copy
    // checking what is there: REST ?include_unhashed=1). Never for routing: a file that is not Ready
    // cannot be used. list_known: the catalogue's files of one kind, by name. find_known: those the
    // keys name, in one pass over the files: by file name (stem, any case) or, once hashed, by full
    // SHA-256, data SHA-256 or an A1111 short hash (10+ leading hex); a name several files share gives
    // each of them.
    std::vector<ModelEntry> list_known(ModelKind kind, std::optional<ModelFamily> lora_arch = std::nullopt,
                                       const Viewer& viewer = {}) const;
    std::vector<ModelEntry> find_known(const std::vector<std::string>& keys, const Viewer& viewer = {}) const;

    // A Ready side unit by its name (exact, as its file or directory is spelled), and the Ready names of
    // a side kind, sorted. Two roots of one role holding the same name: the first Ready one by path.
    std::optional<ModelEntry> find_ready(ModelKind kind, std::string_view name) const;
    std::vector<std::string> ready_names(ModelKind kind) const;
    // Every unit of a side kind that is ON DISK, ready or still to be hashed (not one that failed), sorted.
    // For what is decided by a NAME in the configuration before any file is used: which cache a pinned
    // name belongs to, which card is a tagging card. Nothing that USES a file may ask it.
    std::vector<std::string> unit_names(ModelKind kind) const;

    // The file at `path`, of ANY kind, when it is Ready: how a part the configuration names by its
    // path (a family's text encoder, VAE, adapter) is asked for. And whether a file is registered at
    // all, ready or not (not one that failed): for a PREFERENCE between two files a burrow may hold
    // (which is by what is on disk; whether the preferred one can be used yet is ready_file's).
    // read_failed_file: the file is registered and its last READ failed (it is tried again at the next
    // sweep), which is neither known nor absent.
    std::optional<ModelEntry> ready_file(const std::filesystem::path& path) const override;
    bool known_file(const std::filesystem::path& path) const override;
    bool read_failed_file(const std::filesystem::path& path) const override;
    // A FILE THIS BURROW WROTE AND VERIFIED ITSELF (a private LoRA sent to it, a training save), under
    // a LoRA directory: registered with the hashes it computed over these bytes and read at once, on
    // the caller's thread, so it is Ready when the burrow says it is saved. Nothing hashes it again.
    // `hashes.file_version` is the version they were computed at; a link or rename since moves only
    // the change time. Every verdict is of THESE bytes (an entry of another version, as of a file this
    // name had before, is Reading: the watcher replaces it). Refused: the file is removed and its entry
    // dropped here, so the caller only answers. An adopted file that is Ready makes the per-card model
    // gates again (fire_inventory_settled, LoraAdopted) once discovery is complete (before, the walk's
    // own settle does).
    Adoption adopt_written(const std::filesystem::path& file, const SafetensorsHashes& hashes);
    // THE ONE VERDICT of the file now at the path for a writer of the LoRA of `sha256` (LoraVerdict): what
    // a writer that found the file there, or lost the race to place it, answers by.
    LoraVerdict lora_verdict(const std::filesystem::path& path, std::string_view sha256) const;
    // The registry's state at one moment (ReadySnapshot).
    ReadySnapshot ready_snapshot(const Viewer& viewer = {}) const;

    // The standalone prompt embeddings ([dirs] embeddings), which are known by content: the Ready one
    // of a sha256 (lower case; the first by path when two files are the same bytes), and the set of
    // them, sorted, with a stamp that differs when the set does.
    std::optional<ModelEntry> find_embedding(std::string_view sha256, std::string_view ns = {}) const;
    struct EmbeddingSet {
        std::uint64_t stamp = 0;
        std::vector<std::string> hashes;
    };
    EmbeddingSet embeddings(const Viewer& viewer = {}) const;

    // A Ready file of a kind, for the family parts a burrow holds one of (a VAE, a text encoder).
    using ReadyPick = foxburrow::ReadyPick;
    // (Never a file under a [dirs] moss root: MOSS's own parts, its FLUX.2 VAE among them, are taken by
    // their paths and are no other family's.)
    std::optional<ModelEntry> first_ready(ModelKind kind, ReadyPick pick = ReadyPick::First) const override;
    // Whether a file that may be of `kind` is still to be hashed or read again: one read again that was
    // of that kind, or one not yet read whose kind is not known until then.
    bool reading_files(ModelKind kind) const override;
    // Whether a file lies under a configured [dirs] moss root.
    bool under_moss_root(const std::filesystem::path& file) const;

private:
    // only_new: skip any path already in by_path_ instead of re-registering it.
    // Required by the reconcile sweep -- a plain re-scan OVERWRITES the entry
    // with a fresh Pending one, which would drop a Ready model back into the
    // hash queue and un-advertise it for as long as the re-hash takes. In-place
    // content changes are inotify's job (IN_CLOSE_WRITE), not the sweep's.
    // One root, by its role: a whole-tree walk of .safetensors files, or the units of a side kind.
    void scan_root(const RegistryRoot& root, bool only_new = false);
    void scan_directory(const std::filesystem::path& dir, ModelKind hint,
                        bool only_new = false);
    void scan_units(const RegistryRoot& root, bool only_new);
    // One file of a walk (or one unit's weight file): its cache row read, the entry registered and,
    // unless the row makes it Ready, queued. `known_changed`: a side unit already registered whose
    // files changed, to be retired and registered again.
    // `verified`: the file's hashes, computed by this burrow over these very bytes (adopt_written):
    // the entry takes them and is not queued (the caller reads its header at once).
    void scan_file(const std::filesystem::path& root_dir, bool root_is_moss, ModelKind hint, bool only_new,
                   const std::filesystem::path& file, std::string name, std::vector<Sidecar> sidecars,
                   const SafetensorsHashes* verified = nullptr);
    bool under_side_root(const std::filesystem::path& file) const;

    // Walk every configured directory and register anything the registry does
    // not already know about. The safety net under inotify, which can and does
    // lose events. Returns the number of files newly registered.
    // `full` = every root; else the side roots only (their units have no watcher of their own, so a
    // change to one is seen by a sweep, which must not cost a walk of the whole library).
    std::size_t reconcile(const char* why, bool full);

    void hasher_loop();
    void process_entry(std::shared_ptr<ModelEntry> e);
    // A file that is gone (or was removed by this burrow): its entry, names and hashes dropped, its removal
    // published, the gates made again. Nothing when no entry has the path, or `only` is given and the
    // entry is another.
    void forget_path(const std::string& path, const std::shared_ptr<ModelEntry>& only = nullptr);

    // Put an entry on its hash queue: reread_ for a Rereading one, fresh_ for one to hash.
    // (q_mu_ held; for a reread mu_ too, at least shared: the entry's fields are read)
    void enqueue_locked(const std::shared_ptr<ModelEntry>& e, bool reread);
    void write_last_use();   // hasher thread: note_used's days, to the entries and their cache rows

    // Requires exclusive mu_ and a live by_path_ owner. Classification drops
    // only this entry's obsolete name row. A different incumbent keeps the
    // name; the conflicting entry remains available by path and content hash.
    // Returns false on a checkpoint-name or LoRA-name collision.
    bool publish_name_locked(const std::shared_ptr<ModelEntry>& e,
                             std::vector<ModelReady>& promoted);
    // Remove this owner or contender and prefer a live Ready successor, then
    // a Pending/Hashing one. Waiters exist only for actual name collisions.
    // Both methods require exclusive mu_; notifications run after unlocking.
    void withdraw_name_locked(bool lora, const std::string& name,
                              const std::shared_ptr<ModelEntry>& e,
                              std::vector<ModelReady>& promoted);
    void publish_name_promotions(const std::vector<ModelReady>& promoted);

    // What an entry's failure or withdrawal left to say once mu_ is released: the name it gave up (with its
    // namespace), and the names promoted in its place.
    struct Departure {
        std::optional<std::string> name;
        std::string ns;
        std::vector<ModelReady> promoted;
    };
    // THE ONE FAILURE STEP of an entry (a read that failed, a file that can no longer be read): Failed with
    // `defect` (none for an I/O failure: the sweep reads it again), its name and hash indexes withdrawn, and
    // a model file's change lists marked for the bots. Requires exclusive mu_.
    void fail_entry_locked(const std::shared_ptr<ModelEntry>& e, std::optional<FileVersion> defect,
                           Departure& departure);
    // Says a departure (ModelRemoved for the name, the promotions). With mu_ released.
    void publish_departure(const Departure& departure);
    // THE FILES A JOB COULD NOT OPEN OR READ (model_file_unreadable.hpp's list), taken by the watcher thread
    // at each turn: one still unopenable is withdrawn (a Ready entry Failed with no defect, its fpcache row
    // dropped, so only a READ brings it back, never the row that vouched for the bytes); one gone from its
    // path is forgotten. Each withdrawn file is tried again by the watcher (readable_again) from
    // kWithdrawnFirstTry, the wait doubling to kWithdrawnLongestWait, besides every sweep's retry of a failed
    // read. Both, and `withdrawn_`, are the watcher thread's alone.
    struct Withdrawn {
        std::chrono::steady_clock::time_point next;
        std::chrono::seconds wait;
        bool read_failed = false;   // (a READ of it failed: it must read again, not only open)
    };
    static constexpr std::chrono::seconds kWithdrawnFirstTry{10};
    static constexpr std::chrono::seconds kWithdrawnLongestWait{30 * 60};
    std::unordered_map<std::string, Withdrawn> withdrawn_;
    void withdraw_unreadable();
    // The withdrawn files whose time has come and that read again (they open; one whose read failed reads its
    // first and last block): each is tracked by the watcher as a file written there (read again once it
    // settles), or, one the watcher does not track (a side unit, a file not .safetensors), handed to the sweep.
    // A file stays withdrawn here until it is Ready again, judged (Failed with a defect: its bytes were read)
    // or gone from its path (forgotten), so a read that fails again is tried again on the doubling wait. One
    // that exists but is registered no longer (moved into a refused namespace, say) stays too, at one open per
    // longest wait: bounded by the model files that ever failed a job's read.
    std::vector<std::filesystem::path> readable_again();

    // Hashing-progress reporter. `note_hash_enqueued` is called once per file
    // pushed onto the hash queue (bumps the batch total + opens a batch if one
    // isn't running); `report_hash_progress` is called once per file completed
    // and emits, at most every ~3 s while a bulk batch is in flight, a single
    // human-readable line (count / percent / rate / ETA) — replacing the
    // per-file log spam during the multi-thousand-file startup scan. A "batch"
    // spans from the first enqueue while idle to the moment the queue drains;
    // counts are baseline-relative so each batch reports its own totals.
    void note_hash_enqueued();
    void report_hash_progress();

public:
    // Called once each time the hash queue DRAINS — i.e. every entry enqueued
    // for hashing has finished and the catalog is settled. Fires on the initial
    // cold-start scan and again after every hot-drop batch, so a consumer whose
    // view of the corpus must stay current can refresh on it.
    //
    // The one consumer today is the per-GPU allow_models/deny_models expansion:
    // group aliases are resolved against Ready entries only, and the startup
    // expansion necessarily runs before ANY file has been hashed, so on a box
    // with no .fpcache every group expanded to nothing and the gates were wrong
    // until restart.
    //
    // Runs on a hasher thread with no registry lock held. Exceptions are caught
    // and logged rather than allowed to kill the hasher.
    // The cause says what moved: a settle of the catalogue, or one LoRA this burrow wrote and adopted
    // (adopt_written), which changes nothing but the loras group (a consumer whose gates do not name
    // that group has nothing to redo for it).
    void set_on_inventory_settled(std::function<void(InventoryChange)> cb);

private:
    void fire_inventory_settled(InventoryChange cause = InventoryChange::Settled);
    std::mutex            settled_mu_;
    std::function<void(InventoryChange)> on_inventory_settled_;

    // Returns the FpCache for a directory, creating + loading it on first
    // use. Caches live in the same directory as the file (e.g.
    // /loras/style/.fpcache for files under /loras/style/) — this keeps each
    // category's fingerprints local to the category, so renaming or moving
    // a subtree doesn't trigger re-hashing of unrelated dirs.
    FpCache* cache_for_dir(const std::filesystem::path& dir);

    Config cfg_;
    // (from cfg_.roots, once)
    std::vector<std::filesystem::path> lora_dirs_;
    std::vector<std::filesystem::path> moss_dirs_;
    // The MOSS directories as under_root_prefixes takes them: as spelled, and where they are NOW (a
    // link may be made or turned after the start).
    std::vector<std::string> moss_root_prefixes() const;
    std::set<std::string> named_paths_;             // (Config::named_files; fixed at construction)
    std::vector<std::string> side_root_prefixes_;   // each with a trailing '/'
    // The side units of by_path_, in path order (guarded by mu_; changed wherever by_path_ gains or
    // loses one). What find_ready, ready_names and unit_names read: a handful of entries, not the tree.
    std::map<std::string, std::shared_ptr<ModelEntry>> side_units_;
    // A sweep changed what is listed without a hash (a unit gone, a file ready from its cache row):
    // the reconcile that ran it delivers the settle no hash drain will.
    std::atomic<bool> sweep_changed_{false};
    // The hash queue's current run held something other than embeddings: its drain re-runs the gates
    // and pushes the inventory. (A run of embeddings alone changes neither: their set is told by
    // EmbeddingsChanged, and an upload must not cost every bot a whole inventory.)
    std::atomic<bool> drain_changes_lists_{false};
    // Side roots found missing, so that each is said once (and once more when it is back).
    std::mutex missing_roots_mu_;
    std::set<std::string> missing_roots_;
    // visibility_of's roots: each LoRA directory and embeddings directory, in both spellings, with '/'.
    struct VisibilityRoot {
        std::string prefix;
        bool lora = false;
    };
    std::vector<VisibilityRoot> visibility_roots_;
    // The directories under ns/ refused as no namespace, each said once.
    mutable std::mutex refused_ns_mu_;
    mutable std::set<std::string> refused_ns_dirs_;
    // THE ADMISSION OF A FOUND FILE by where it lies, for every road a file is registered by (the walk,
    // the watcher): its namespace, or nothing for a place no file may have (under ns/ in no valid
    // namespace), said once per directory and not registered.
    std::optional<std::string> admitted_namespace(const std::filesystem::path& file) const;
    // A LoRA name the viewer does not see because its own namespace has a file of that name (mu_ held).
    bool shadowed_locked(const ModelEntry& e, const Viewer& viewer) const;
    std::mutex caches_mu_;                              // guards caches_ + dir_to_cache_
    std::vector<std::unique_ptr<FpCache>> caches_;      // owned; one per actual containing dir
    std::unordered_map<std::string, FpCache*> dir_to_cache_;

    mutable FairSharedMutex mu_;
    std::unordered_map<std::string, std::shared_ptr<ModelEntry>> by_path_;
    std::unordered_map<std::string, std::shared_ptr<ModelEntry>> ckpt_by_lname_;
    std::unordered_map<std::string, std::shared_ptr<ModelEntry>> lora_by_lname_;
    using NameWaiters = std::unordered_map<std::string,
                                         std::vector<std::weak_ptr<ModelEntry>>>;
    // Guarded by mu_, like the owner maps; unique names allocate no wait list.
    NameWaiters ckpt_name_waiters_;
    NameWaiters lora_name_waiters_;
    // Content-fingerprint indexes for find_by_hash(). Populated when an entry
    // transitions to Ready (both hashes are empty until then) and cleared when
    // the file is removed. Cover every kind, not just checkpoints/LoRAs, so the
    // detail endpoint can resolve any model by hash.
    std::unordered_map<std::string, std::shared_ptr<ModelEntry>> by_sha256_;
    std::unordered_map<std::string, std::shared_ptr<ModelEntry>> by_sha256_data_;

    // The hash queues (below) and their lock.
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    // THREE queues, served in this order (under q_mu_):
    //   prioritized_  files a refused job named (prioritize), newest ask first;
    //   reread_       Rereading files, last used first, then by path: each is one header read and returns a
    //                 file to the lists, so they go ahead of
    //   fresh_        files to be hashed, in the order found.
    struct Queued {
        std::shared_ptr<ModelEntry> entry;
        bool fresh;   // to be hashed (counted in fresh_pending_), not one to be read again
    };
    std::deque<Queued> prioritized_;
    // (keyed (-last_use_day, path) as they were when queued; a multimap: two entries may share a key)
    std::multimap<std::pair<std::int32_t, std::string>, std::shared_ptr<ModelEntry>> reread_;
    std::deque<std::shared_ptr<ModelEntry>> fresh_;
    bool queues_empty_locked() const { return prioritized_.empty() && reread_.empty() && fresh_.empty(); }
    // note_used's record: the day each file was last noted, and the ones not yet written to their rows.
    std::mutex use_mu_;
    std::unordered_map<std::string, std::int32_t> use_noted_;
    std::vector<std::pair<std::filesystem::path, std::int32_t>> use_unwritten_;
    bool use_pending_ = false;   // (under q_mu_) a hasher is asked to write them
    // Files queued or in a hasher that are to be HASHED (many of them: the per-file log line goes quiet).
    std::atomic<std::uint64_t> fresh_pending_{0};
    // While a backlog is worked through, the card gates (which hold NAMES expanded from groups) are
    // settled again every kBacklogSettleMs, so a file that became ready minutes into an hours-long
    // backlog is under its card's allow/deny lists then and not at the backlog's end. Steady-clock ms.
    static constexpr std::int64_t kBacklogSettleMs = 5000;
    std::atomic<std::int64_t> backlog_settled_ms_{0};

    std::vector<std::thread> hashers_;
    // Discovery runs OFF the startup path (see start()): the daemon must be
    // listening and able to serve a warm model while the rest of the library
    // is still being walked.
    std::thread              scan_thread_;
    std::atomic<bool> started_{false};
    std::atomic<bool> stopping_{false};

    // Set once, by the scan thread, when every tier has been walked. A plain
    // atomic and nothing more: no condvar, because nothing is allowed to WAIT
    // on discovery -- see discovery_complete().
    std::atomic<bool> discovery_done_{false};

    // Reconcile runs on its OWN thread, never on the watcher.
    //
    // The sweep is a full directory walk, and on a cold ZFS metadata cache
    // that measured 970 s on maltose. Running it inline on the watcher would
    // stop the inotify fd being drained for the whole walk -- and the trigger
    // for it is a queue overflow, which only happens during a bulk copy, so
    // the walk would block draining at exactly the moment events are arriving
    // fastest and cause the next overflow itself.
    std::thread                     reconcile_thread_;
    std::mutex                      reconcile_mu_;
    std::condition_variable         reconcile_cv_;
    bool                            reconcile_requested_ = false;
    bool                            reconcile_full_ = false;   // the pending request asks for every root
    // Earliest time the pending request may run (see request_reconcile's
    // `defer`). Guarded by reconcile_mu_; the latest request wins.
    std::chrono::steady_clock::time_point reconcile_not_before_{};
    void reconcile_loop();
public:
    // Ask for a sweep. Returns immediately; the work happens on the reconcile
    // thread. Safe to call from the watcher.
    //
    // `defer` holds the sweep back for that long. A directory appearing under
    // a watched root asks for one, but a file being MOVED into that directory
    // is announced by an inotify MOVED_FROM/MOVED_TO pair that the watcher
    // reconciles into an in-place relocation. If the sweep runs first it
    // registers the destination path as a brand-new entry, the pair then
    // falls apart into a removal plus a re-hash, and the model vanishes from
    // advertisement for the length of the hash. Pairs settle within the
    // 200 ms pairing window; a short deferral lets them.
    void request_reconcile(std::chrono::milliseconds defer = std::chrono::milliseconds(0), bool full = true);
private:

    // Hashing-progress accounting. Totals are cumulative for the daemon's
    // life; per-batch display is derived against the baselines captured at
    // batch start. `hash_bulk_mode_` (set when the pending backlog exceeds a
    // few files) tells process_entry to demote its per-file "hashed X" line to
    // debug so only the periodic progress line shows at info level.
    std::atomic<std::uint64_t> hash_total_{0};   // files ever enqueued for hashing
    std::atomic<std::uint64_t> hash_done_{0};     // files ever completed (ready or failed)
    std::atomic<bool>          hash_bulk_mode_{false};
    std::mutex                 progress_mu_;       // guards the fields below
    bool        prog_running_   = false;           // a batch is in flight
    bool        prog_ticked_    = false;           // emitted ≥1 progress line this batch
    std::uint64_t prog_base_total_ = 0;            // hash_total_ at batch start
    std::uint64_t prog_base_done_  = 0;            // hash_done_  at batch start
    std::uint64_t prog_last_done_  = 0;            // hash_done_ at last progress line
    double        prog_rate_       = 0.0;          // smoothed files/sec (EMA)
    std::chrono::steady_clock::time_point prog_start_{};  // batch start
    std::chrono::steady_clock::time_point prog_last_{};   // last progress line

    // ATOMIC: attach() publishes this from the main thread AFTER start() has
    // already launched the hasher and watcher threads, all of which read it to
    // publish ModelReady / ModelDiscovered / ModelRemoved. As a plain pointer
    // that store raced every one of those reads — benign on x86-64, undefined by
    // the standard and reportable by TSAN.
    std::atomic<EventBus*> bus_{nullptr};

    // inotify-backed filesystem watch for live ModelDiscovered /
    // ModelRemoved events. Started by start() after the initial
    // scan; joined by destructor.
    int                                       inotify_fd_ = -1;
    std::thread                               watch_thread_;
    std::unordered_map<int, std::string>      wd_to_dir_;
    // Directories watched ONLY for a single-file root in them (set before the watcher starts): what
    // else happens there is not the registry's.
    std::set<std::string>                     file_root_parents_;
    std::mutex                                wd_mu_;
    void                                      watch_loop();
    bool                                      add_watch_locked(
                                                const std::filesystem::path& dir);
    void                                      add_watch_tree_locked(
                                                const std::filesystem::path& dir);
};

// THE SOURCE OF SIDE UNITS for the caches that load them (upscalers, taggers, background removers, the
// two embedders): the registry of the Dispatcher that owns one, set at its construction and cleared at its
// end. A cache asks these two and nothing else: it walks no directory and tests no file for itself.
// (Not const: adopt_written registers the files this burrow writes, through the same registry.)
void set_unit_registry(ModelRegistry* registry);
std::optional<ModelEntry> ready_unit(ModelKind kind, std::string_view name);   // nullopt: unknown or not ready
std::vector<std::string> ready_unit_names(ModelKind kind);
std::optional<ModelEntry> ready_file(const std::filesystem::path& path);   // (ModelRegistry::ready_file)
Adoption adopt_written(const std::filesystem::path& file, const SafetensorsHashes& hashes);   // (ModelRegistry::adopt_written)
// (ModelRegistry::known_file; in a tool that has no registry, whether the file is on the disk)
bool known_file(const std::filesystem::path& path);
// (ModelRegistry::lora_verdict; Pending with no registry)
LoraVerdict lora_verdict(const std::filesystem::path& path, std::string_view sha256);
// THE unit a request that names none is given: the kind's usual one when it is ready (RealESRGAN_x2plus for
// an upscaler, JTP-3 for a tagger, RMBG-2.0 for a background remover), else the first ready by name. Empty
// when the kind has no ready unit. The one empty-name rule for the side kinds.
std::string default_unit_name(ModelKind kind);

}  // namespace foxburrow
