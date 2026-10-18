#pragma once

// KV page manager for the Gemma 4 engine (LLM_DESIGN §5.2, §5.3): paged
// storage for both layer groups, the prefix cache, and admission that refuses
// at once and never preempts.
//
// Pages. All layers share one pool of equal-size pages, so neither layer type
// owns a fixed share of the card (REQUIREMENTS 10). The 30 layers form six
// groups of five: group 0 is the five global layers, groups 1-5 the sliding
// layers in order. A page holds five layers' worth of one group:
//   - sliding groups: 16 tokens (K and V, 8 heads x 256);
//   - the global group: 64 tokens (only n = t / rms(t), 2 heads x 512, a
//     quarter of a sliding token's bytes),
// so every page is the same size whatever the KV dtype. Prefix reuse is
// therefore on 64-token boundaries.
//
// Prefix cache. Each 16-token block of a prompt has a chain hash over every
// token before its end (SHA-256, image tokens hashed together with their
// image's embedding digest, so two images never share cached KV). A full page
// is registered under (group, hash at its end). Pages whose last holder
// leaves stay cached and evictable, in three tiers. A prefix match needs every
// global page below where it ends but a sliding group's pages only for the
// window ending there, so:
//   - warm, evicted last and written to RAM: global pages; the sliding
//     windows ending where a later turn resumes; any window a prefix match
//     has used (a shared system prompt's); a parked reply's window at its
//     end (it resumes there). A later turn resumes at the prompt's end
//     (rounded down to the global page; a next turn that renders the reply
//     differently resumes there) and, for a sequence that read its prompt
//     to its last full 16-token block, at its end (a next turn that carries
//     the reply as generated: marked at release, so a window page passed
//     during the reply and evicted meanwhile is gone, and that turn resumes
//     at the prompt's end) -- but for a prompt that ends with system turns
//     after the conversation (the bot's reminder and notices follow its
//     history; the reply's own turn may follow them), where the first of
//     them begins: the bot's next turn goes on there, its history then the
//     reply's turn, and resumes nowhere later (that point is often a global
//     page or more short of the prompt's end, its window then holding pages
//     no window at the end does: warming the end's lost the turn's prefix
//     under pressure). A prompt of system turns only (the bot's condense
//     request) warms no window (its windows are tepid). A run of system
//     turns longer than the scan (8,192 tokens) counts as none, and so does
//     a parked reply's re-admission once its reply is past the scan (its
//     windows then both warm, more kept, never less). Developer turns are
//     not system turns here. Warm stays until the page is reused;
//   - tepid, evicted after every cold page, kept on the card only: for a
//     prompt that ends with system turns, the windows at its prompt's end
//     and at its end (a client that keeps such a turn in its history and
//     goes on after the reply). The bot's own next turn never uses them,
//     and a tepid page outlives every cold page however old: cold pages
//     serve only a branch at their point, rarer still;
//   - cold, evicted first: every other sliding page (those a sequence passed
//     inside its prompt or its reply), useful only to a branch at that point.
// Within a tier the least recently used goes first, the deepest first among
// equals, so a shared trunk outlives its branches. (One tier, a long prompt's
// passed sliding pages, the newest, pushed every other conversation's pages
// out: four 20-29K conversations kept one. Passed reply pages warm, a long
// reply would do the same within the warm tier.)
//
// Admission. One atomic step under the manager's lock: a free sequence slot,
// every referenced image still cached, and the request's pages funded beside
// everything already admitted. Funded means: free + evictable pages cover
// every live sequence's outstanding charge, the new request's, and one shared
// reserve for the prompt chunk in flight (sliding pages a chunk holds beyond
// its window until the next step releases them). A sequence is charged for
// each page it allocates until that page is free or evictable again -- also
// when it released the page while another sequence still holds it -- so a
// shared page can never be counted as room twice. A cached prefix's pages
// are pinned, not allocated: its global pages are left out of the limit, and
// each of its window's sliding pages that was room when pinned is credited
// against the sliding limit (the window it fills is pages the sequence will
// not take until it slides past them), so it is not counted twice, held and
// reserved. A credited page has one holder, its sequence: the credit ends,
// the limit growing back, when that sequence lets go of it and it is room
// again; an admission that pins a credited page revokes the credit (the
// sequence's limit grows back, funded by that admission like its own
// pages), so a shared window is counted in each holder's limit, as an
// unshared one was before, and a revoked credit is not given back when the
// page again has one holder (capacity, never safety). (During the first
// prompt chunk after a cached prefix, the window's pages the chunk passes
// are still held: past the shortened limit they are the chunk reserve's,
// which is what it is for; gemma4_kv_check's credited_chunks shows a step's
// chunks fit it.)
// Nothing admitted can later run out of pages; no sequence is preempted.

#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace foxburrow::gemma4 {

inline constexpr int kGroups = 6;                 // 0 global, 1-5 sliding
inline constexpr int kLayersPerGroup = 5;
inline constexpr int kSlidingPageTokens = 16;
inline constexpr int kGlobalPageTokens = 64;
inline constexpr int kHashBlock = 16;             // chain-hash granularity

inline int page_tokens(int group) { return group == 0 ? kGlobalPageTokens : kSlidingPageTokens; }

// Which group and which slot within it a model layer uses.
struct LayerSlot { int group; int slot; };
std::array<LayerSlot, 30> layer_slots(const std::vector<bool>& global_layer);

struct Digest { std::array<std::uint8_t, 16> bytes{}; bool operator==(const Digest&) const = default; };
struct DigestHash { std::size_t operator()(const Digest& d) const noexcept; };

// An image's soft-token run inside a prompt.
struct ImageSpan {
    std::int64_t start = 0;            // index of its first <|image|> token
    std::int64_t length = 0;           // soft tokens
    std::array<std::uint8_t, 32> sha256{};   // of the embedding bytes, computed by the burrow
};

// Chain hashes at every 16-token boundary: result[k] covers tokens [0, 16(k+1)).
std::vector<Digest> chain_hashes(std::span<const std::int32_t> tokens, std::span<const ImageSpan> images);
// Appends the hashes of the full blocks of `tokens` that `chain` lacks.
void extend_chain_hashes(std::vector<Digest>& chain, std::span<const std::int32_t> tokens,
                         std::span<const ImageSpan> images);

struct KvLimits {
    std::int64_t pages = 0;          // physical pages in the pool
    int slots = 32;                  // sequence slots (llm_slots)
    std::int64_t context = 65536;    // tokens one sequence may hold (llm_context)
    std::int64_t step_tokens = 2048; // most new tokens one step reads (chunk budget)
    int window = 1024;
};

// Slots and Pages: not now (another request's end makes room). Context and
// Capacity: never (longer than a sequence may be; more pages than the pool
// has with nothing else in it). ImageMissing: until the images are sent.
enum class Refusal { None, Slots, Pages, Context, ImageMissing, Capacity };
const char* to_string(Refusal r);

class KvManager {
public:
    explicit KvManager(KvLimits limits);
    // The pages set aside for the prompt chunks of steps of `step_tokens`:
    // a pool must hold more.
    static std::int64_t chunk_reserve(std::int64_t step_tokens);

    struct Admission {
        Refusal refusal = Refusal::None;
        int sequence = -1;              // slot index when admitted
        std::int64_t cached_tokens = 0; // prefix already in the cache; reading starts here
        std::vector<std::size_t> missing_images;   // ImageMissing: indices of the images not covered
    };
    // `tokens` is the whole prompt; `max_new` the generation limit, of which
    // `first_new` is reserved now (-1: all of it; grow() reserves the rest
    // as the reply grows). Images listed in `by_reference` were sent without
    // data and must be cached. `hashes`: the prompt's chain_hashes, when the
    // caller has them.
    // `cached` false: no prefix taken from the cache (read whole; its pages
    // then count as room, where a matched prefix pins its window's beside
    // the budget).
    Admission admit(std::span<const std::int32_t> tokens, std::span<const ImageSpan> images,
                    std::span<const std::size_t> by_reference, std::int64_t max_new, std::int64_t first_new = -1,
                    const std::vector<Digest>* hashes = nullptr, bool cached = true);
    // What admit() would refuse now whatever the other sequences hold
    // (Context, Capacity, ImageMissing), reserving nothing: None means only
    // Slots or Pages could keep it out, until room frees.
    Admission check(std::span<const std::int32_t> tokens, std::span<const ImageSpan> images,
                    std::span<const std::size_t> by_reference, std::int64_t max_new,
                    const std::vector<Digest>* hashes = nullptr);
    // The sequence's pages reserved through `total_tokens` (at most its
    // prompt and max_new): false, nothing changed, when the pool cannot
    // fund them beside what the others hold.
    bool grow(int sequence, std::int64_t total_tokens);

    // Before a step reads tokens [from, to) of `sequence`: drop the sliding
    // pages no query at or after `from` can see, then hold pages up to `to`.
    // False (holding nothing new) when the chunk's pages beyond the
    // sequence's own limit do not fit the shared chunk reserve this step;
    // the scheduler then reads a shorter chunk.
    bool prepare(int sequence, std::int64_t from, std::int64_t to);
    // After the step: register the pages that became full, so later requests
    // can reuse them. `tokens` is every token of the sequence so far.
    void commit(int sequence, std::span<const std::int32_t> tokens);
    // The sequence ended (finished, failed, or its client left), or was
    // parked (`parked`: it comes back for what it committed, so the window
    // at its end is warm whatever its prompt's shape).
    void release(int sequence, bool parked = false);

    // Page tables for the attention kernels: per group, the page holding each
    // page-sized run of positions, -1 where it was released behind the window.
    const std::vector<std::int32_t>& page_table(int sequence, int group) const;

    // ---- The CPU tier (LLM_DESIGN §5.4) ----
    // Warm pages that leave every holder are copied to RAM once (write-back:
    // a page's content is final by then), and a prefix match takes a page
    // from RAM where the card's cache let it go: a new page on the card, its
    // bytes copied back before any step reads them. The RAM side (a segment
    // of pages in the burrow's host memory domain, which may drop it any
    // time) is the engine's; here only where each page is.
    //
    // A page in RAM: its segment and slot there, and the segment's
    // keep-alive (weak: the host pool decides how long it lives).
    struct HostPage {
        std::uint64_t segment = 0;
        std::int32_t slot = 0;
        std::weak_ptr<void> owner;
    };
    // A page to copy to RAM, into its segment's slot.
    struct WriteBack { std::int32_t page; int group; Digest key; std::int32_t slot = 0; };
    // A page an admission took from RAM: the card page (its group and key),
    // where its bytes are, the segment kept alive until they are copied, and
    // the sequence (slot, epoch) it was taken for.
    struct Restore {
        std::int32_t page = -1;
        int group = 0;
        Digest key{};
        HostPage from;
        std::shared_ptr<void> pin;
        int sequence = -1;
        std::uint64_t epoch = 0;
    };
    // Turns the tier on (admission then matches pages in RAM too).
    void enable_host_tier();
    // Up to `most` warm evictable pages not yet in RAM, for one segment
    // (marking nothing: the segment's RAM is found first, which may drop
    // older segments, whose end takes this manager's lock).
    std::vector<WriteBack> take_writebacks(std::size_t most);
    // Of those, the ones still to copy (cached under the same key, nobody's,
    // not in RAM), marked: each stays evictable, but a taker passes over it,
    // or waits for copied() when nothing else is left.
    std::vector<WriteBack> claim_writebacks(std::span<const WriteBack> candidates);
    // The page's bytes are out (no lock: a taker may be waiting on it).
    void copied(std::int32_t page);
    // The claimed pages are in RAM in `segment`, each at its slot (owner
    // null: they were not kept).
    void finish_writebacks(std::span<const WriteBack> pages, std::uint64_t segment, const std::weak_ptr<void>& owner);
    // The host pool dropped a segment: its pages are no longer in RAM.
    void forget_host(std::uint64_t segment, std::span<const std::pair<int, Digest>> pages);
    // The restores admissions asked for since the last call; the engine
    // copies them to the card before any step reads them, then restored().
    std::vector<Restore> take_restores();
    // Their bytes are on the card: the pages are cached as any other.
    void restored(std::span<const Restore> done);

    struct Stats {
        std::int64_t pages = 0, free = 0, evictable = 0, held = 0, outstanding = 0, reserve = 0;
        std::int64_t warm = 0;    // of the evictable, the warm tier
        std::int64_t tepid = 0;   // and the tepid
        int live = 0, slots = 0;
        std::int64_t host_pages = 0;   // pages in RAM (the CPU tier)
    };
    Stats stats() const;

    // Testing: every invariant the class keeps, checked from scratch. Throws.
    void verify() const;

private:
    // A cached page's eviction tier (see the prefix cache above): the lower goes first.
    enum Heat : std::uint8_t { kCold = 0, kTepid = 1, kWarm = 2 };
    struct Page {
        std::int32_t refs = 0;
        int group = -1;
        bool cached = false;
        Heat heat = kCold;             // it only rises until the page is taken again
        Digest key{};
        std::int64_t position = 0;     // first token it holds, for eviction order
        std::uint64_t used = 0;        // LRU stamp
        int charged_to = -1;           // sequence slot charged for it, -1 none
        std::uint64_t charged_epoch = 0;
        // The sequence whose sliding limit counts it (a window page an
        // admission pinned while it was room, its only holder since: see
        // Admission), -1 none.
        int credited_to = -1;
        std::uint64_t credited_epoch = 0;
        bool queued = false;           // a write-back candidate (writeback_queue_)
    };
    struct Sequence {
        bool live = false;
        std::uint64_t epoch = 0;       // distinguishes slot reuse for charges
        std::int64_t limit = 0;        // pages it may be charged for at once
        std::int64_t charged = 0;
        std::int64_t credits = 0;      // pages credited to it (its limit that much less)
        std::int64_t prompt_tokens = 0;
        // Where a later turn resumes reading its prompt (a multiple of the
        // global page; see the prefix cache above), and whether its prompt
        // ends with system turns (its windows at the prompt's end and after
        // its reply then tepid).
        std::int64_t resume_at = 0;
        bool trailing_system = false;
        std::int64_t total_tokens = 0; // the tokens its limit funds: the prompt and the reply reserved so far
        std::int64_t held_until = 0;   // positions [0, held_until) have pages
        std::array<std::vector<std::int32_t>, kGroups> pages;
        std::vector<Digest> hashes;    // chain hashes of its full blocks so far
        std::vector<ImageSpan> images;
    };

    KvLimits limits_;
    mutable std::mutex mu_;
    std::vector<Page> pages_;
    std::vector<std::int32_t> free_;
    // Evictable cached pages ordered by (heat, used, -position): begin() goes first.
    using EvictKey = std::tuple<Heat, std::uint64_t, std::int64_t>;
    static EvictKey evict_key(const Page& p) { return {p.heat, p.used, -p.position}; }
    std::map<EvictKey, std::int32_t> evictable_;
    std::array<std::unordered_map<Digest, std::int32_t, DigestHash>, kGroups> cache_;
    std::vector<Sequence> sequences_;
    std::uint64_t clock_ = 0;
    std::uint64_t epochs_ = 0;
    std::int64_t outstanding_ = 0;     // sum over live sequences of max(0, limit - charged)
    std::int64_t overflow_ = 0;        // sum over live sequences of max(0, charged - limit)
    std::int64_t reserve_ = 0;         // shared chunk reserve, in pages

    // The CPU tier: where each page in RAM is, per group by key; pages that
    // went warm and evictable, to be written back (checked again when taken);
    // pages whose bytes a write-back is copying out (a taker waits: set
    // under the lock, cleared without it); restores waiting for the engine,
    // each with the sequence whose admission asked.
    bool host_tier_ = false;
    std::array<std::unordered_map<Digest, HostPage, DigestHash>, kGroups> host_;
    std::vector<std::int32_t> writeback_queue_;
    std::unique_ptr<std::atomic<bool>[]> copying_;
    std::vector<Restore> restores_;
    // The segment of a page in RAM, kept alive (null: not in RAM, or its
    // segment is going).
    std::shared_ptr<void> host_pin(int group, const Digest& key) const;
    void queue_writeback(std::int32_t page);

    std::int64_t sliding_limit(std::int64_t total_tokens) const;
    std::int64_t funded_room() const { return static_cast<std::int64_t>(free_.size() + evictable_.size()); }
    // admit() and check(): `reserve` false stops before anything is reserved
    // (and before the slot and room checks, which depend on the others).
    Admission admit_or_check(std::span<const std::int32_t> tokens, std::span<const ImageSpan> images,
                             std::span<const std::size_t> by_reference, std::int64_t max_new, std::int64_t first_new,
                             const std::vector<Digest>* hashes, bool cached, bool reserve);
    std::int32_t take_page(int sequence, int group, std::int64_t position);
    void hold(std::int32_t page);
    // `heat`: the tier of the reuse point the page is at, if any (a page's
    // tier only rises).
    void drop(std::int32_t page, Heat heat);
    // A live sequence's limit by `delta`, its share of the totals with it.
    void adjust_limit(Sequence& s, std::int64_t delta);
    // The first token of the window a request resuming at `end` (a multiple
    // of the global page) reads: the window ending there, and at the
    // prompt's own end (its length a multiple of the global page) the one
    // ending a global page before it as well, where the same prompt sent
    // again resumes (its last token is read again, for the logits).
    std::int64_t window_from(const Sequence& s, std::int64_t end) const;
    // Raises to `heat` the cached sliding pages of the window(s) ending at
    // `end` (window_from on; within the sequence's full blocks), wherever
    // they are: held, or already passed and evictable.
    void warm_window(const Sequence& s, std::int64_t end, Heat heat);
    void promote(std::int32_t page, Heat heat);
    void touch(std::int32_t page);
};

}  // namespace foxburrow::gemma4
