#include "foxburrow/gemma4_kv.hpp"
#include "foxburrow/gemma4_tokenizer.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>

namespace foxburrow::gemma4 {

namespace {

[[noreturn]] void broken(const std::string& what) {
    throw std::logic_error("gemma4 kv: " + what);
}

std::int64_t ceil_div(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }

// How far back from a prompt's end its trailing system turns are looked for
// (the bot's are a few hundred tokens).
constexpr std::int64_t kResumeScan = 8192;

// Where the system turns after a prompt's conversation begin: the `<|turn>`
// of the first of the system turns its last turns are (the reply's own model
// turn, the generation prompt, aside when it is last), or -1 when its last
// turn before that is no system turn, or the run goes on past the scan (its
// start unknown). A next turn shares the prompt up to and with that
// `<|turn>`: its history goes on there, a reply's turn in place of the
// system one.
std::int64_t trailing_system_turns(std::span<const std::int32_t> tokens) {
    const auto n = static_cast<std::int64_t>(tokens.size());
    const std::int64_t from = std::max<std::int64_t>(0, n - kResumeScan);
    std::int64_t first = -1;
    bool last = true;
    for (std::int64_t i = n; i-- > from;) {
        if (tokens[static_cast<std::size_t>(i)] != kTurn) continue;
        const auto role = i + 1 < n ? tokens[static_cast<std::size_t>(i + 1)] : -1;
        const bool reply = last && role == kRoleModel;
        last = false;
        if (reply) continue;
        if (role != kRoleSystem) return first;
        first = i;
    }
    // (a run reaching the prompt's start is whole: a prompt of system turns only)
    return from == 0 ? first : -1;
}

// Where a prompt of `tokens` tokens sent again resumes: the longest multiple
// of the global page short of its whole (its last token is read again, for
// the logits). A global page before its end when its length is a multiple of
// one, where its window starts 4 pages a group earlier than the end's.
std::int64_t resend_point(std::int64_t tokens) {
    return std::max<std::int64_t>(0, tokens - 1) / kGlobalPageTokens * kGlobalPageTokens;
}

}  // namespace

std::array<LayerSlot, 30> layer_slots(const std::vector<bool>& global_layer) {
    if (global_layer.size() != 30) broken("expected 30 layers");
    std::array<LayerSlot, 30> out{};
    int globals = 0, sliding = 0;
    for (std::size_t l = 0; l < global_layer.size(); ++l) {
        if (global_layer[l]) {
            out[l] = {0, globals++};
        } else {
            out[l] = {1 + sliding / kLayersPerGroup, sliding % kLayersPerGroup};
            ++sliding;
        }
    }
    if (globals != kLayersPerGroup || sliding != kLayersPerGroup * (kGroups - 1)) broken("unexpected layer types");
    return out;
}

std::size_t DigestHash::operator()(const Digest& d) const noexcept {
    std::size_t h;
    std::memcpy(&h, d.bytes.data(), sizeof h);
    return h;
}

std::vector<Digest> chain_hashes(std::span<const std::int32_t> tokens, std::span<const ImageSpan> images) {
    std::vector<Digest> out;
    extend_chain_hashes(out, tokens, images);
    return out;
}

void extend_chain_hashes(std::vector<Digest>& out, std::span<const std::int32_t> tokens,
                         std::span<const ImageSpan> images) {
    const std::size_t blocks = tokens.size() / kHashBlock;
    if (blocks <= out.size()) return;
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), &EVP_MD_CTX_free);
    if (!ctx) throw std::bad_alloc();
    Digest previous = out.empty() ? Digest{} : out.back();
    const std::size_t first = out.size();
    out.resize(blocks);
    for (std::size_t k = first; k < blocks; ++k) {
        const auto b0 = static_cast<std::int64_t>(k * kHashBlock), b1 = b0 + kHashBlock;
        if (EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1
            || EVP_DigestUpdate(ctx.get(), previous.bytes.data(), previous.bytes.size()) != 1
            || EVP_DigestUpdate(ctx.get(), tokens.data() + b0, kHashBlock * sizeof(std::int32_t)) != 1)
            throw std::runtime_error("gemma4 kv: SHA-256 failed");
        // An image's tokens are all the same id: the block is told apart by
        // which image it holds and where inside that image it starts.
        for (const auto& image : images) {
            if (image.start + image.length <= b0 || image.start >= b1) continue;
            const std::int64_t offset = b0 - image.start;
            if (EVP_DigestUpdate(ctx.get(), image.sha256.data(), image.sha256.size()) != 1
                || EVP_DigestUpdate(ctx.get(), &offset, sizeof offset) != 1)
                throw std::runtime_error("gemma4 kv: SHA-256 failed");
        }
        unsigned char full[EVP_MAX_MD_SIZE];
        unsigned int n = 0;
        if (EVP_DigestFinal_ex(ctx.get(), full, &n) != 1 || n < 16) throw std::runtime_error("gemma4 kv: SHA-256 failed");
        std::memcpy(previous.bytes.data(), full, previous.bytes.size());
        out[k] = previous;
    }
}

const char* to_string(Refusal r) {
    switch (r) {
        case Refusal::None:         return "none";
        case Refusal::Slots:        return "slots";
        case Refusal::Pages:        return "blocks";
        case Refusal::Context:      return "context";
        case Refusal::ImageMissing: return "embeddings_needed";
        case Refusal::Capacity:     return "capacity";
    }
    return "unknown";
}

KvManager::KvManager(KvLimits limits) : limits_(limits) {
    if (limits_.pages <= 0 || limits_.slots <= 0 || limits_.context <= 0 || limits_.step_tokens <= 0
        || limits_.window != 1024)
        broken("invalid limits");
    pages_.resize(static_cast<std::size_t>(limits_.pages));
    free_.reserve(pages_.size());
    for (auto p = static_cast<std::int32_t>(pages_.size()); p-- > 0;) free_.push_back(p);
    sequences_.resize(static_cast<std::size_t>(limits_.slots));
    reserve_ = chunk_reserve(limits_.step_tokens);
    if (reserve_ >= limits_.pages) broken("the pool cannot hold even the chunk reserve");
    copying_ = std::make_unique<std::atomic<bool>[]>(static_cast<std::size_t>(limits_.pages));
}

// ---- The CPU tier -----------------------------------------------------------------

void KvManager::enable_host_tier() {
    std::lock_guard lock(mu_);
    host_tier_ = true;
}

void KvManager::queue_writeback(std::int32_t page) {
    auto& p = pages_[static_cast<std::size_t>(page)];
    if (!host_tier_ || p.queued) return;
    p.queued = true;
    writeback_queue_.push_back(page);
}

std::vector<KvManager::WriteBack> KvManager::take_writebacks(std::size_t most) {
    std::lock_guard lock(mu_);
    std::vector<WriteBack> out;
    std::size_t taken = 0;
    for (; taken < writeback_queue_.size() && out.size() < most; ++taken) {
        const auto page = writeback_queue_[taken];
        auto& p = pages_[static_cast<std::size_t>(page)];
        p.queued = false;
        // (still what made it a candidate: cached, warm, nobody's, not in RAM)
        if (!p.cached || p.heat != kWarm || p.refs != 0 || copying_[static_cast<std::size_t>(page)].load(std::memory_order_relaxed)
            || host_[static_cast<std::size_t>(p.group)].contains(p.key))
            continue;
        out.push_back({page, p.group, p.key, static_cast<std::int32_t>(out.size())});
    }
    writeback_queue_.erase(writeback_queue_.begin(), writeback_queue_.begin() + static_cast<std::ptrdiff_t>(taken));
    return out;
}

std::vector<KvManager::WriteBack> KvManager::claim_writebacks(std::span<const WriteBack> candidates) {
    std::lock_guard lock(mu_);
    std::vector<WriteBack> out;
    for (const auto& w : candidates) {
        const auto& p = pages_[static_cast<std::size_t>(w.page)];
        auto& copying = copying_[static_cast<std::size_t>(w.page)];
        if (!p.cached || p.heat != kWarm || p.group != w.group || !(p.key == w.key) || p.refs != 0
            || copying.load(std::memory_order_relaxed) || host_[static_cast<std::size_t>(p.group)].contains(p.key))
            continue;
        copying.store(true, std::memory_order_relaxed);
        // (slots packed: the segment's tail stays unused when some went meanwhile)
        out.push_back(w);
        out.back().slot = static_cast<std::int32_t>(out.size() - 1);
    }
    return out;
}

void KvManager::copied(std::int32_t page) {
    copying_[static_cast<std::size_t>(page)].store(false, std::memory_order_release);
}

void KvManager::finish_writebacks(std::span<const WriteBack> pages, std::uint64_t segment,
                                  const std::weak_ptr<void>& owner) {
    std::lock_guard lock(mu_);
    for (const auto& w : pages) {
        copying_[static_cast<std::size_t>(w.page)].store(false, std::memory_order_release);
        // (the bytes are the key's whatever became of the page since)
        if (!owner.expired()) host_[static_cast<std::size_t>(w.group)].try_emplace(w.key, HostPage{segment, w.slot, owner});
    }
}

void KvManager::forget_host(std::uint64_t segment, std::span<const std::pair<int, Digest>> pages) {
    std::lock_guard lock(mu_);
    for (const auto& [group, key] : pages) {
        auto& map = host_[static_cast<std::size_t>(group)];
        const auto found = map.find(key);
        if (found != map.end() && found->second.segment == segment) map.erase(found);
    }
}

std::shared_ptr<void> KvManager::host_pin(int group, const Digest& key) const {
    if (!host_tier_) return nullptr;
    const auto& map = host_[static_cast<std::size_t>(group)];
    const auto found = map.find(key);
    return found == map.end() ? nullptr : found->second.owner.lock();
}

std::vector<KvManager::Restore> KvManager::take_restores() {
    std::lock_guard lock(mu_);
    return std::exchange(restores_, {});
}

void KvManager::restored(std::span<const Restore> done) {
    std::lock_guard lock(mu_);
    for (const auto& r : done) {
        const auto& s = sequences_[static_cast<std::size_t>(r.sequence)];
        auto& p = pages_[static_cast<std::size_t>(r.page)];
        // (the sequence it was taken for still holds it)
        if (!s.live || s.epoch != r.epoch || p.refs <= 0 || p.cached || p.group != r.group) continue;
        auto& map = cache_[static_cast<std::size_t>(r.group)];
        if (map.contains(r.key)) continue;
        p.cached = true;
        p.key = r.key;
        p.heat = kWarm;   // (a proven reuse point)
        map.emplace(r.key, r.page);
    }
}

std::int64_t KvManager::chunk_reserve(std::int64_t step_tokens) {
    // A prompt chunk of C tokens holds up to ceil(C/16) + 1 sliding pages per
    // group beyond its window until the next step releases them; one step
    // reads at most step_tokens. prepare() refuses a chunk this cannot fund.
    return (kGroups - 1) * (ceil_div(step_tokens, kSlidingPageTokens) + 4);
}

std::int64_t KvManager::sliding_limit(std::int64_t total_tokens) const {
    return (kGroups - 1) * (ceil_div(std::min<std::int64_t>(total_tokens, limits_.window), kSlidingPageTokens) + 1);
}

void KvManager::touch(std::int32_t page) {
    pages_[static_cast<std::size_t>(page)].used = ++clock_;
}

void KvManager::hold(std::int32_t page) {
    auto& p = pages_[static_cast<std::size_t>(page)];
    if (p.refs == 0) {
        if (!p.cached || evictable_.erase(evict_key(p)) != 1) broken("holding a page that is not evictable");
    }
    ++p.refs;
    touch(page);
}

void KvManager::promote(std::int32_t page, Heat heat) {
    auto& p = pages_[static_cast<std::size_t>(page)];
    if (p.heat >= heat) return;
    if (p.refs > 0) {
        p.heat = heat;
        return;
    }
    if (!p.cached || evictable_.erase(evict_key(p)) != 1) broken("promoting a page that is neither held nor evictable");
    p.heat = heat;
    evictable_.emplace(evict_key(p), page);
    if (heat == kWarm) queue_writeback(page);
}

void KvManager::warm_window(const Sequence& s, std::int64_t end, Heat heat) {
    const auto last = std::min<std::int64_t>(end / kSlidingPageTokens, static_cast<std::int64_t>(s.hashes.size()));
    for (std::int64_t i = std::max<std::int64_t>(0, last - limits_.window / kSlidingPageTokens); i < last; ++i) {
        for (int g = 1; g < kGroups; ++g) {
            const auto& map = cache_[static_cast<std::size_t>(g)];
            const auto found = map.find(s.hashes[static_cast<std::size_t>(i)]);
            if (found != map.end()) promote(found->second, heat);
        }
    }
}

void KvManager::adjust_limit(Sequence& s, std::int64_t delta) {
    const auto before_out = std::max<std::int64_t>(0, s.limit - s.charged);
    const auto before_over = std::max<std::int64_t>(0, s.charged - s.limit);
    s.limit += delta;
    outstanding_ += std::max<std::int64_t>(0, s.limit - s.charged) - before_out;
    overflow_ += std::max<std::int64_t>(0, s.charged - s.limit) - before_over;
}

void KvManager::drop(std::int32_t page, Heat heat) {
    auto& p = pages_[static_cast<std::size_t>(page)];
    if (p.refs <= 0) broken("dropping a page nobody holds");
    p.heat = std::max(p.heat, heat);
    if (--p.refs > 0) {
        if (p.credited_to >= 0) broken("a credited page with another holder");
        return;
    }
    touch(page);
    if (p.cached) {
        evictable_.emplace(evict_key(p), page);
        if (p.heat == kWarm) queue_writeback(page);
    } else {
        p.group = -1;
        free_.push_back(page);
    }
    // The page is room again: its allocator's charge ends now, not when it let go.
    if (p.charged_to >= 0) {
        auto& s = sequences_[static_cast<std::size_t>(p.charged_to)];
        if (s.live && s.epoch == p.charged_epoch) {
            const auto before_out = std::max<std::int64_t>(0, s.limit - s.charged);
            const auto before_over = std::max<std::int64_t>(0, s.charged - s.limit);
            --s.charged;
            outstanding_ += std::max<std::int64_t>(0, s.limit - s.charged) - before_out;
            overflow_ += std::max<std::int64_t>(0, s.charged - s.limit) - before_over;
        }
        p.charged_to = -1;
    }
    // And a credit on it (its holder, the credited sequence, let go): the
    // limit it shortened grows back with the room.
    if (p.credited_to >= 0) {
        auto& s = sequences_[static_cast<std::size_t>(p.credited_to)];
        if (!s.live || s.epoch != p.credited_epoch) broken("a credit outliving its sequence");
        adjust_limit(s, +1);
        --s.credits;
        p.credited_to = -1;
    }
}

std::int32_t KvManager::take_page(int sequence, int group, std::int64_t position) {
    std::int32_t page;
    if (!free_.empty()) {
        page = free_.back();
        free_.pop_back();
    } else if (!evictable_.empty()) {
        // The first in eviction order that no write-back is copying out
        // (those are one segment's at most, 64: there is one write-back
        // thread, a segment at a time); only were every one copying
        // would it wait for the first's copy, which needs no lock (its
        // segment's RAM was found before the pages were claimed).
        auto victim_at = evictable_.begin();
        for (auto it = evictable_.begin(); it != evictable_.end(); ++it)
            if (!copying_[static_cast<std::size_t>(it->second)].load(std::memory_order_acquire)) {
                victim_at = it;
                break;
            }
        page = victim_at->second;
        evictable_.erase(victim_at);
        while (copying_[static_cast<std::size_t>(page)].load(std::memory_order_acquire)) std::this_thread::yield();
        auto& victim = pages_[static_cast<std::size_t>(page)];
        cache_[static_cast<std::size_t>(victim.group)].erase(victim.key);
        victim.cached = false;
    } else {
        broken("no page left for an admitted sequence");
    }
    auto& s = sequences_[static_cast<std::size_t>(sequence)];
    auto& p = pages_[static_cast<std::size_t>(page)];
    p.refs = 1;
    p.group = group;
    p.cached = false;
    p.heat = kCold;
    p.position = position;
    p.charged_to = sequence;
    p.charged_epoch = s.epoch;
    p.credited_to = -1;   // (a credit ends when its page is room: none on a page taken)
    touch(page);
    const auto before_out = std::max<std::int64_t>(0, s.limit - s.charged);
    const auto before_over = std::max<std::int64_t>(0, s.charged - s.limit);
    ++s.charged;
    outstanding_ += std::max<std::int64_t>(0, s.limit - s.charged) - before_out;
    overflow_ += std::max<std::int64_t>(0, s.charged - s.limit) - before_over;
    return page;
}

KvManager::Admission KvManager::admit(std::span<const std::int32_t> tokens, std::span<const ImageSpan> images,
                                      std::span<const std::size_t> by_reference, std::int64_t max_new,
                                      std::int64_t first_new, const std::vector<Digest>* hashes, bool cached) {
    return admit_or_check(tokens, images, by_reference, max_new, first_new, hashes, cached, true);
}

KvManager::Admission KvManager::check(std::span<const std::int32_t> tokens, std::span<const ImageSpan> images,
                                      std::span<const std::size_t> by_reference, std::int64_t max_new,
                                      const std::vector<Digest>* hashes) {
    return admit_or_check(tokens, images, by_reference, max_new, -1, hashes, true, false);
}

bool KvManager::grow(int sequence, std::int64_t total_tokens) {
    std::lock_guard lock(mu_);
    auto& s = sequences_.at(static_cast<std::size_t>(sequence));
    if (!s.live || total_tokens > limits_.context) broken("bad growth");
    if (total_tokens <= s.total_tokens) return true;
    const std::int64_t more = ceil_div(total_tokens, kGlobalPageTokens) - ceil_div(s.total_tokens, kGlobalPageTokens)
                            + sliding_limit(total_tokens) - sliding_limit(s.total_tokens);
    if (more == 0) {
        // (the same pages: nothing more to fund)
        s.total_tokens = total_tokens;
        return true;
    }
    // The larger limit's share of the totals, funded as admission funds one.
    const auto outstanding = outstanding_ + std::max<std::int64_t>(0, s.limit + more - s.charged)
                           - std::max<std::int64_t>(0, s.limit - s.charged);
    const auto overflow = overflow_ + std::max<std::int64_t>(0, s.charged - s.limit - more)
                        - std::max<std::int64_t>(0, s.charged - s.limit);
    if (funded_room() < outstanding + (reserve_ - overflow)) return false;
    s.limit += more;
    s.total_tokens = total_tokens;
    outstanding_ = outstanding;
    overflow_ = overflow;
    return true;
}

KvManager::Admission KvManager::admit_or_check(std::span<const std::int32_t> tokens, std::span<const ImageSpan> images,
                                               std::span<const std::size_t> by_reference, std::int64_t max_new,
                                               std::int64_t first_new, const std::vector<Digest>* given,
                                               bool cached, bool reserve) {
    Admission result;
    const auto n = static_cast<std::int64_t>(tokens.size());
    const std::int64_t total = n + std::max<std::int64_t>(0, max_new);   // the most it may grow to
    if (n == 0 || total > limits_.context) {
        result.refusal = Refusal::Context;
        return result;
    }
    // Grown to its whole length in an empty pool with nothing cached, more
    // pages than the pool has: never admitted. (Judged cold: a cached prefix
    // pins its window's pages beside the sliding budget, and could make a
    // request that fits look as if it never would.)
    if (ceil_div(total, kGlobalPageTokens) + sliding_limit(total) > limits_.pages - reserve_) {
        result.refusal = Refusal::Capacity;
        return result;
    }
    // (only the images' coverage is left for a check, and it needs the hashes)
    if (!reserve && by_reference.empty()) return result;
    // The tokens reserved now: the prompt, and the reply's first part.
    const std::int64_t reserved = first_new < 0 ? total : n + std::min(std::max<std::int64_t>(0, max_new), first_new);
    // Hashing is the expensive part and needs no lock.
    std::vector<Digest> computed;
    if (!given) computed = chain_hashes(tokens, images);
    const auto& hashes = given ? *given : computed;
    if (hashes.size() != static_cast<std::size_t>(n / kHashBlock)) broken("prompt hashes of another length");
    const auto trailing = trailing_system_turns(tokens);

    // The RAM segments a match keeps alive while it is judged (let go after
    // the lock: a segment's end takes the lock to forget its pages).
    std::vector<std::shared_ptr<void>> pins;
    std::lock_guard lock(mu_);
    // Where block k's page of group g is: on the card, in RAM (its segment
    // kept alive in `pins`), or neither.
    enum class Where { None, Card, Host };
    std::array<std::unordered_map<std::size_t, std::shared_ptr<void>>, kGroups> host_found;
    const auto where = [&](int g, std::size_t k) {
        const auto& key = hashes[k];
        if (cache_[static_cast<std::size_t>(g)].contains(key)) return Where::Card;
        if (!host_tier_) return Where::None;
        auto& found = host_found[static_cast<std::size_t>(g)];
        if (const auto known = found.find(k); known != found.end()) return known->second ? Where::Host : Where::None;
        auto pin = host_pin(g, key);
        const bool ok = static_cast<bool>(pin);
        if (pin) pins.push_back(pin);
        found.emplace(k, std::move(pin));
        return ok ? Where::Host : Where::None;
    };
    int slot = -1;
    for (std::size_t i = 0; i < sequences_.size(); ++i) {
        if (!sequences_[i].live) { slot = static_cast<int>(i); break; }
    }
    if (slot < 0 && reserve) {
        result.refusal = Refusal::Slots;
        return result;
    }

    // Longest cached prefix L: a multiple of the global page, short of the
    // whole prompt (the last token must be read to produce logits), with
    // every global page below L and every sliding page of the window ending
    // at L cached in all five sliding groups.
    // (none when the caller reads it whole)
    // (a page in RAM counts as cached: it is copied back before it is read)
    const std::int64_t cap = cached ? ((n - 1) / kGlobalPageTokens) * kGlobalPageTokens : 0;
    std::int64_t global_run = 0;   // tokens covered by consecutive cached global pages
    while (global_run + kGlobalPageTokens <= cap) {
        const auto k = static_cast<std::size_t>((global_run + kGlobalPageTokens) / kHashBlock - 1);
        if (where(0, k) == Where::None) break;
        global_run += kGlobalPageTokens;
    }
    std::int64_t L = 0;
    if (global_run > 0) {
        // From the longest down, the first whose window (its last 64 sliding
        // pages) is whole in every sliding group. A page absent in some group
        // rules out every candidate whose window holds it: the next tried
        // ends at or before it. (Only the windows tried are looked up, so a
        // long prompt asks RAM about one window, not every page.)
        const std::int64_t window_pages = limits_.window / kSlidingPageTokens;
        std::int64_t cand = global_run;
        while (cand > 0) {
            const auto end = cand / kSlidingPageTokens;
            const auto begin = std::max<std::int64_t>(0, end - window_pages);
            std::int64_t absent = -1;
            for (auto i = end; i-- > begin && absent < 0;)
                for (int g = 1; g < kGroups; ++g)
                    if (where(g, static_cast<std::size_t>(i)) == Where::None) {
                        absent = i;
                        break;
                    }
            if (absent < 0) {
                L = cand;
                break;
            }
            // (the largest multiple of the global page whose window ends at or before `absent`)
            cand = absent * kSlidingPageTokens / kGlobalPageTokens * kGlobalPageTokens;
        }
    }

    for (std::size_t i : by_reference) {
        if (i >= images.size()) broken("image reference out of range");
        const auto& image = images[i];
        if (image.start + image.length > L) result.missing_images.push_back(i);
    }
    if (!result.missing_images.empty()) {
        result.refusal = Refusal::ImageMissing;
        return result;
    }

    // The pages the prefix relies on, in table order (global, then each
    // sliding group's window): the card's (pinned; how many of them count as
    // room today, cached with no holder), or -1 for one in RAM (a new page,
    // its bytes copied back: charged to the sequence like any it allocates).
    // A window page pinned while it is room is credited: it fills a slot of
    // the sliding limit the sequence will not take a page for. One credited
    // to another sequence (its only holder) has its credit revoked: shared,
    // it is counted in each holder's limit, the other's growing back by one,
    // which this admission funds.
    struct Need { int group; std::int64_t index; std::size_t block; bool credit; };
    std::vector<Need> needs;
    std::vector<std::int32_t> pinned;
    std::int64_t pinned_evictable = 0, global_on_card = 0, credits = 0;
    std::vector<std::int32_t> revoked;
    auto note = [&](int g, std::int64_t index, std::size_t k) {
        needs.push_back({g, index, k, false});
        const auto& map = cache_[static_cast<std::size_t>(g)];
        if (const auto found = map.find(hashes[k]); found != map.end()) {
            pinned.push_back(found->second);
            const auto& p = pages_[static_cast<std::size_t>(found->second)];
            if (p.refs == 0) {
                ++pinned_evictable;
                if (g > 0) {
                    needs.back().credit = true;
                    ++credits;
                }
            } else if (p.credited_to >= 0) {
                revoked.push_back(found->second);
            }
            if (g == 0) ++global_on_card;
        } else {
            pinned.push_back(-1);
        }
    };
    const std::int64_t global_matched = L / kGlobalPageTokens;
    for (std::int64_t j = 0; j < global_matched; ++j)
        note(0, j, static_cast<std::size_t>((j + 1) * (kGlobalPageTokens / kHashBlock) - 1));
    const std::int64_t first_window = std::max<std::int64_t>(0, L / kSlidingPageTokens - limits_.window / kSlidingPageTokens);
    for (int g = 1; g < kGroups; ++g)
        for (std::int64_t i = first_window; i < L / kSlidingPageTokens; ++i) note(g, i, static_cast<std::size_t>(i));

    // (the window holds at most 64 pages a group, the sliding limit 65: never
    // negative)
    const std::int64_t limit = ceil_div(reserved, kGlobalPageTokens) - global_on_card + sliding_limit(reserved) - credits;
    if (!reserve) return result;
    // (a revoked credit adds one to its sequence's outstanding charge, or
    // takes one from its overflow: either way one more to fund)
    const auto revoked_pages = static_cast<std::int64_t>(revoked.size());
    if (funded_room() - pinned_evictable < outstanding_ + (reserve_ - overflow_) + limit + revoked_pages) {
        result.refusal = Refusal::Pages;
        return result;
    }
    for (const auto page : revoked) {
        auto& p = pages_[static_cast<std::size_t>(page)];
        auto& owner = sequences_[static_cast<std::size_t>(p.credited_to)];
        adjust_limit(owner, +1);
        --owner.credits;
        p.credited_to = -1;
    }

    auto& s = sequences_[static_cast<std::size_t>(slot)];
    s = Sequence{};
    s.live = true;
    s.epoch = ++epochs_;
    s.limit = limit;
    s.prompt_tokens = n;
    s.resume_at = (trailing < 0 ? n : trailing + 1) / kGlobalPageTokens * kGlobalPageTokens;
    s.trailing_system = trailing >= 0;
    s.total_tokens = reserved;
    s.held_until = L;
    s.hashes.assign(hashes.begin(), hashes.begin() + static_cast<std::ptrdiff_t>(L / kHashBlock));
    s.images.assign(images.begin(), images.end());
    outstanding_ += limit;
    s.pages[0].assign(static_cast<std::size_t>(global_matched), -1);
    for (int g = 1; g < kGroups; ++g) s.pages[static_cast<std::size_t>(g)].assign(static_cast<std::size_t>(L / kSlidingPageTokens), -1);
    // The matched prefix is a proven reuse point (a shared system prompt, a
    // conversation's earlier turn): its pages stay warm from now on. The
    // card's are held first, so taking pages for those in RAM cannot evict them.
    for (std::size_t i = 0; i < needs.size(); ++i) {
        if (pinned[i] < 0) continue;
        hold(pinned[i]);
        auto& p = pages_[static_cast<std::size_t>(pinned[i])];
        p.heat = kWarm;
        if (needs[i].credit) {
            p.credited_to = slot;
            p.credited_epoch = s.epoch;
            ++s.credits;
        }
        s.pages[static_cast<std::size_t>(needs[i].group)][static_cast<std::size_t>(needs[i].index)] = pinned[i];
    }
    for (std::size_t i = 0; i < needs.size(); ++i) {
        if (pinned[i] >= 0) continue;
        const auto& need = needs[i];
        const auto& key = hashes[need.block];
        const auto page = take_page(slot, need.group, need.index * page_tokens(need.group));
        s.pages[static_cast<std::size_t>(need.group)][static_cast<std::size_t>(need.index)] = page;
        const auto& from = host_[static_cast<std::size_t>(need.group)].at(key);
        restores_.push_back(Restore{page, need.group, key, from,
                                    host_found[static_cast<std::size_t>(need.group)].at(need.block), slot, s.epoch});
    }

    result.sequence = slot;
    result.cached_tokens = L;
    return result;
}

bool KvManager::prepare(int sequence, std::int64_t from, std::int64_t to) {
    std::lock_guard lock(mu_);
    auto& s = sequences_.at(static_cast<std::size_t>(sequence));
    if (!s.live || from < 0 || to < from || to > s.total_tokens || from > s.held_until) broken("bad prepare range");
    // Sliding pages no query at or after `from` can see: a key k is visible
    // to query q iff q - k < window, so page i is dead once 16i + 16 <= from - 1023.
    // Those of the window ending where a later turn resumes (resume_at: the
    // prompt's end, or where its trailing system turns begin) go warm; for a
    // prompt ending with system turns, those of the window at its end tepid;
    // those of the window where the same prompt sent again resumes
    // (resend_point: a retry; apart from those only for a prompt whose
    // length is a multiple of the global page, 4 pages a group before the
    // end's) as the prompt's end is, warm or, ending with system turns,
    // tepid; the rest cold (release() raises the windows at the sequence's
    // end).
    const std::int64_t dead = (from - (limits_.window - 1)) / kSlidingPageTokens;
    const auto window_of = [&](std::int64_t end) {
        return std::pair{std::max<std::int64_t>(0, end - limits_.window) / kSlidingPageTokens, end / kSlidingPageTokens};
    };
    const auto [first_warm, end_warm] = window_of(s.resume_at);
    const auto [first_tepid, end_tepid] =
        s.trailing_system ? window_of(s.prompt_tokens / kGlobalPageTokens * kGlobalPageTokens) : std::pair<std::int64_t, std::int64_t>{0, 0};
    const auto [first_resend, end_resend] = window_of(resend_point(s.prompt_tokens));
    for (int g = 1; g < kGroups; ++g) {
        auto& table = s.pages[static_cast<std::size_t>(g)];
        for (std::int64_t i = 0; i < std::min<std::int64_t>(dead, static_cast<std::int64_t>(table.size())); ++i) {
            auto& page = table[static_cast<std::size_t>(i)];
            if (page >= 0) {
                const bool resend = i >= first_resend && i < end_resend;
                const bool warm = (i >= first_warm && i < end_warm) || (resend && !s.trailing_system);
                const bool tepid = (i >= first_tepid && i < end_tepid) || (resend && s.trailing_system);
                drop(page, warm ? kWarm : tepid ? kTepid : kCold);
                page = -1;
            }
        }
    }
    std::int64_t needed = 0;
    for (int g = 0; g < kGroups; ++g) {
        const auto have = static_cast<std::int64_t>(s.pages[static_cast<std::size_t>(g)].size());
        needed += std::max<std::int64_t>(0, ceil_div(to, page_tokens(g)) - have);
    }
    const auto over_after = std::max<std::int64_t>(0, s.charged + needed - s.limit);
    const auto over_now = std::max<std::int64_t>(0, s.charged - s.limit);
    if (overflow_ + (over_after - over_now) > reserve_) return false;
    for (int g = 0; g < kGroups; ++g) {
        auto& table = s.pages[static_cast<std::size_t>(g)];
        while (static_cast<std::int64_t>(table.size()) * page_tokens(g) < to) {
            const auto position = static_cast<std::int64_t>(table.size()) * page_tokens(g);
            table.push_back(take_page(sequence, g, position));
        }
    }
    s.held_until = std::max(s.held_until, to);
    return true;
}

void KvManager::commit(int sequence, std::span<const std::int32_t> tokens) {
    std::lock_guard lock(mu_);
    auto& s = sequences_.at(static_cast<std::size_t>(sequence));
    if (!s.live || static_cast<std::int64_t>(tokens.size()) > s.held_until) broken("bad commit");
    extend_chain_hashes(s.hashes, tokens, s.images);
    for (int g = 0; g < kGroups; ++g) {
        auto& table = s.pages[static_cast<std::size_t>(g)];
        const std::int64_t per = page_tokens(g);
        for (std::size_t i = 0; i < table.size(); ++i) {
            const std::int64_t end = static_cast<std::int64_t>(i + 1) * per;
            if (end > static_cast<std::int64_t>(tokens.size())) break;
            if (table[i] < 0) continue;
            auto& p = pages_[static_cast<std::size_t>(table[i])];
            if (p.cached) continue;
            const auto& key = s.hashes[static_cast<std::size_t>(end / kHashBlock - 1)];
            auto& map = cache_[static_cast<std::size_t>(g)];
            if (map.contains(key)) continue;   // the same content is already cached elsewhere
            p.cached = true;
            p.key = key;
            map.emplace(key, table[i]);
        }
    }
}

void KvManager::release(int sequence, bool parked) {
    // (its restores' segments let go after the lock: a segment's end takes it)
    std::vector<Restore> dropped;
    std::lock_guard lock(mu_);
    auto& s = sequences_.at(static_cast<std::size_t>(sequence));
    if (!s.live) return;
    // Restores not yet copied: never copied now (the pages go back below).
    for (auto it = restores_.begin(); it != restores_.end();) {
        if (it->sequence == sequence && it->epoch == s.epoch) {
            dropped.push_back(std::move(*it));
            it = restores_.erase(it);
        } else {
            ++it;
        }
    }
    // Its global pages go warm, its sliding pages cold; then the windows a
    // later turn can resume at rise, wherever their pages are now: where it
    // resumes (resume_at: its prompt's end, or where its trailing system
    // turns begin) warm, once it read that far (already warm if passed while
    // reading, still held if the reply was short); for a prompt that ends
    // with system turns, its prompt's end tepid; where the same prompt sent
    // again resumes (resend_point; a retry) as its prompt's end is (warm, and
    // so written back to RAM, or tepid); and, once it read its prompt
    // to its last full 16-token block, the end of what it committed, warm
    // (tepid for a prompt ending with system turns). (A window page passed
    // during the reply was cold until now; under page pressure it may be
    // gone, and that turn then resumes at the prompt's end.) Parked, it
    // comes back for what it committed: that window warm in any case.
    for (int g = 0; g < kGroups; ++g) {
        auto& table = s.pages[static_cast<std::size_t>(g)];
        for (auto page : table)
            if (page >= 0) drop(page, g == 0 ? kWarm : kCold);
        table.clear();
    }
    const auto committed = static_cast<std::int64_t>(s.hashes.size()) * kHashBlock;
    const std::int64_t prompt_end = s.prompt_tokens / kGlobalPageTokens * kGlobalPageTokens;
    const std::int64_t committed_end = committed / kGlobalPageTokens * kGlobalPageTokens;
    if (committed >= s.resume_at) warm_window(s, s.resume_at, kWarm);
    if (s.trailing_system && committed >= prompt_end) warm_window(s, prompt_end, kTepid);
    if (const auto resend = resend_point(s.prompt_tokens); committed >= resend)
        warm_window(s, resend, s.trailing_system ? kTepid : kWarm);
    if (parked)
        warm_window(s, committed_end, kWarm);
    else if (committed >= s.prompt_tokens / kHashBlock * kHashBlock)
        warm_window(s, committed_end, s.trailing_system ? kTepid : kWarm);
    outstanding_ -= std::max<std::int64_t>(0, s.limit - s.charged);
    overflow_ -= std::max<std::int64_t>(0, s.charged - s.limit);
    s.live = false;
}

const std::vector<std::int32_t>& KvManager::page_table(int sequence, int group) const {
    return sequences_.at(static_cast<std::size_t>(sequence)).pages.at(static_cast<std::size_t>(group));
}

KvManager::Stats KvManager::stats() const {
    std::lock_guard lock(mu_);
    Stats st;
    st.pages = limits_.pages;
    st.free = static_cast<std::int64_t>(free_.size());
    st.evictable = static_cast<std::int64_t>(evictable_.size());
    const auto from = [&](Heat heat) {
        return evictable_.lower_bound(EvictKey{heat, 0, std::numeric_limits<std::int64_t>::min()});
    };
    st.warm = static_cast<std::int64_t>(std::distance(from(kWarm), evictable_.end()));
    st.tepid = static_cast<std::int64_t>(std::distance(from(kTepid), from(kWarm)));
    st.held = st.pages - st.free - st.evictable;
    st.outstanding = outstanding_;
    st.reserve = reserve_ - overflow_;
    st.slots = limits_.slots;
    for (const auto& s : sequences_) st.live += s.live ? 1 : 0;
    for (const auto& map : host_) st.host_pages += static_cast<std::int64_t>(map.size());
    return st;
}

void KvManager::verify() const {
    std::lock_guard lock(mu_);
    std::vector<std::int32_t> refs(pages_.size(), 0);
    std::vector<std::int64_t> charged(sequences_.size(), 0), credited(sequences_.size(), 0);
    std::int64_t outstanding = 0, overflow = 0;
    for (std::size_t si = 0; si < sequences_.size(); ++si) {
        const auto& s = sequences_[si];
        if (!s.live) {
            for (const auto& table : s.pages) if (!table.empty()) broken("dead sequence holds pages");
            continue;
        }
        for (const auto& table : s.pages)
            for (const auto page : table)
                if (page >= 0) ++refs[static_cast<std::size_t>(page)];
        outstanding += std::max<std::int64_t>(0, s.limit - s.charged);
        overflow += std::max<std::int64_t>(0, s.charged - s.limit);
    }
    std::vector<char> state(pages_.size(), 0);
    for (const auto p : free_) {
        if (state[static_cast<std::size_t>(p)]++) broken("page free twice");
        if (pages_[static_cast<std::size_t>(p)].refs != 0 || pages_[static_cast<std::size_t>(p)].cached) broken("free page in use");
    }
    for (const auto& [key, p] : evictable_) {
        if (state[static_cast<std::size_t>(p)]++) broken("evictable page listed twice");
        const auto& page = pages_[static_cast<std::size_t>(p)];
        if (page.refs != 0 || !page.cached || key != evict_key(page)) broken("evictable page inconsistent");
    }
    for (std::size_t p = 0; p < pages_.size(); ++p) {
        const auto& page = pages_[p];
        if (page.refs != refs[p]) broken("reference count disagrees with the page tables");
        if (page.refs > 0 && state[p]) broken("held page also free or evictable");
        if (page.refs == 0 && !state[p]) broken("page lost");
        if (page.charged_to >= 0) {
            const auto& s = sequences_[static_cast<std::size_t>(page.charged_to)];
            if (page.refs == 0) broken("charge on a page that is room");
            if (s.live && s.epoch == page.charged_epoch) ++charged[static_cast<std::size_t>(page.charged_to)];
        }
        if (page.credited_to >= 0) {
            // (one holder, the live sequence credited, at the place the
            // page's positions have in its table)
            if (page.refs != 1) broken("a credited page held other than once");
            if (page.group <= 0) broken("credit on a page that is no sliding page");
            if (page.charged_to >= 0) broken("credit on a page that is charged");
            const auto& s = sequences_[static_cast<std::size_t>(page.credited_to)];
            if (!s.live || s.epoch != page.credited_epoch) broken("a credit outliving its sequence");
            const auto& table = s.pages[static_cast<std::size_t>(page.group)];
            const auto index = static_cast<std::size_t>(page.position / page_tokens(page.group));
            if (index >= table.size() || table[index] != static_cast<std::int32_t>(p)) broken("a credit on a page its sequence does not hold");
            ++credited[static_cast<std::size_t>(page.credited_to)];
        }
        if (page.cached) {
            const auto found = cache_[static_cast<std::size_t>(page.group)].find(page.key);
            if (found == cache_[static_cast<std::size_t>(page.group)].end() || found->second != static_cast<std::int32_t>(p))
                broken("cached page missing from its map");
        }
    }
    for (int g = 0; g < kGroups; ++g)
        for (const auto& [key, p] : cache_[static_cast<std::size_t>(g)]) {
            const auto& page = pages_[static_cast<std::size_t>(p)];
            if (!page.cached || page.group != g || !(page.key == key)) broken("cache map points at a stale page");
        }
    for (std::size_t si = 0; si < sequences_.size(); ++si) {
        if (sequences_[si].live && sequences_[si].charged != charged[si]) broken("charge count disagrees");
        if (sequences_[si].live && sequences_[si].credits != credited[si]) broken("credit count disagrees");
    }
    if (outstanding != outstanding_ || overflow != overflow_) broken("outstanding totals disagree");
    if (overflow_ > reserve_) broken("chunk overflow beyond the reserve");
    if (funded_room() < outstanding_ + (reserve_ - overflow_)) broken("admitted work is not funded");
}

}  // namespace foxburrow::gemma4
