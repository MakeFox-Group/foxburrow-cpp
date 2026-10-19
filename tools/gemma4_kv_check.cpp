// gemma4_kv_check — the KV page manager's invariants under scripted and random
// workloads. Host only; every operation is followed by verify(), which
// recomputes every count from scratch.
//
//   gemma4_kv_check [random rounds]

#include "foxburrow/gemma4_kv.hpp"
#include "foxburrow/gemma4_tokenizer.hpp"

#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace foxburrow::gemma4;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::vector<std::int32_t> prompt(std::size_t n, std::int32_t seed) {
    std::vector<std::int32_t> t(n);
    for (std::size_t i = 0; i < n; ++i) t[i] = static_cast<std::int32_t>((seed * 7919 + i * 31) % 250000);
    return t;
}

// Read a whole sequence the way the engine does: chunks of `chunk`, then
// `generate` single tokens, committing after every step.
bool run(KvManager& kv, int seq, std::vector<std::int32_t> tokens, std::int64_t from,
         std::int64_t chunk, std::int64_t generate) {
    const auto n = static_cast<std::int64_t>(tokens.size());
    for (std::int64_t a = from; a < n;) {
        auto c = std::min(chunk, n - a);
        while (!kv.prepare(seq, a, a + c)) {
            if (c == 1) return false;
            c = (c + 1) / 2;
        }
        kv.verify();
        kv.commit(seq, std::span<const std::int32_t>(tokens).first(static_cast<std::size_t>(a + c)));
        kv.verify();
        a += c;
    }
    for (std::int64_t g = 0; g < generate; ++g) {
        const auto pos = static_cast<std::int64_t>(tokens.size());
        if (!kv.prepare(seq, pos, pos + 1)) return false;
        tokens.push_back(static_cast<std::int32_t>(1000 + g));
        kv.commit(seq, tokens);
        kv.verify();
    }
    return true;
}

void scripted() {
    KvLimits limits;
    limits.pages = 4000;
    limits.slots = 4;
    limits.context = 65536;
    limits.step_tokens = 512;
    KvManager kv(limits);
    kv.verify();

    // A first conversation, read cold.
    const auto a = prompt(3000, 1);
    auto r = kv.admit(a, {}, {}, 100);
    check(r.refusal == Refusal::None && r.cached_tokens == 0, "cold admission");
    check(run(kv, r.sequence, a, 0, 512, 100), "cold run");
    kv.release(r.sequence);
    kv.verify();

    // The same prompt again reuses the cached prefix: a multiple of 64, short of the whole.
    r = kv.admit(a, {}, {}, 10);
    check(r.refusal == Refusal::None && r.cached_tokens == 2944, "warm admission reuses 2944 of 3000 tokens, got "
          + std::to_string(r.cached_tokens));
    check(run(kv, r.sequence, a, r.cached_tokens, 512, 10), "warm run");
    const int first = r.sequence;

    // A longer conversation sharing that prefix, concurrently.
    auto b = a;
    const auto extra = prompt(700, 2);
    b.insert(b.end(), extra.begin(), extra.end());
    auto rb = kv.admit(b, {}, {}, 10);
    check(rb.refusal == Refusal::None && rb.cached_tokens >= 2944, "shared-prefix admission");
    check(run(kv, rb.sequence, b, rb.cached_tokens, 256, 10), "shared-prefix run");
    kv.release(first);
    kv.verify();
    kv.release(rb.sequence);
    kv.verify();

    // An image referenced by hash alone is refused until it is cached.
    std::vector<std::int32_t> with_image = prompt(200, 3);
    for (int i = 0; i < 280; ++i) with_image.push_back(258880);
    const auto tail = prompt(100, 4);
    with_image.insert(with_image.end(), tail.begin(), tail.end());
    ImageSpan image;
    image.start = 200;
    image.length = 280;
    image.sha256[0] = 0xAB;
    const std::size_t ref[] = {0};
    auto ri = kv.admit(with_image, std::span<const ImageSpan>(&image, 1), ref, 10);
    check(ri.refusal == Refusal::ImageMissing && ri.missing_images.size() == 1, "uncached image is refused");
    ri = kv.admit(with_image, std::span<const ImageSpan>(&image, 1), {}, 10);
    check(ri.refusal == Refusal::None, "inline image admitted");
    check(run(kv, ri.sequence, with_image, 0, 512, 10), "image run");
    kv.release(ri.sequence);
    kv.verify();
    ri = kv.admit(with_image, std::span<const ImageSpan>(&image, 1), ref, 10);
    check(ri.refusal == Refusal::None && ri.cached_tokens >= 480, "cached image admitted by reference");
    // A different image at the same place shares nothing past it.
    ImageSpan other = image;
    other.sha256[0] = 0xCD;
    auto ro = kv.admit(with_image, std::span<const ImageSpan>(&other, 1), {}, 10);
    check(ro.refusal == Refusal::None && ro.cached_tokens <= 192, "a different image does not reuse KV");
    kv.release(ri.sequence);
    kv.release(ro.sequence);
    kv.verify();

    // Slots and context.
    check(kv.admit(prompt(70000, 5), {}, {}, 10).refusal == Refusal::Context, "context limit");
    std::vector<int> held;
    for (int i = 0; i < 4; ++i) {
        const auto p = prompt(100, 10 + i);
        auto rs = kv.admit(p, {}, {}, 10);
        check(rs.refusal == Refusal::None, "slot admission");
        held.push_back(rs.sequence);
    }
    check(kv.admit(prompt(100, 20), {}, {}, 10).refusal == Refusal::Slots, "slot limit");
    // A queued request's check: only the slots keep this one out (it may
    // wait); the context limit never mends.
    check(kv.check(prompt(100, 20), {}, {}, 10).refusal == Refusal::None, "check passes what only slots refuse");
    check(kv.check(prompt(70000, 5), {}, {}, 10).refusal == Refusal::Context, "check refuses past the context");
    kv.verify();
    for (int s : held) kv.release(s);
    kv.verify();

    // More pages than the whole pool: never admitted, by admit or check.
    KvLimits small = limits;
    small.pages = 1000;
    KvManager tight(small);
    const auto huge = prompt(60000, 30);
    check(tight.admit(huge, {}, {}, 10).refusal == Refusal::Capacity, "capacity: admit");
    check(tight.check(huge, {}, {}, 10).refusal == Refusal::Capacity, "capacity: check");
    check(tight.admit(prompt(3000, 31), {}, {}, 10).refusal == Refusal::None, "a request that fits the small pool");
    tight.verify();

    // A reply reserved in parts (64 tokens of max_new 20000 now), grown as it
    // goes; growth the pool cannot fund is refused and changes nothing.
    KvManager grown(small);   // 1000 pages, 180 the chunk reserve: 820 to fund
    const auto ga = prompt(1000, 40);
    auto long_reply = grown.admit(ga, {}, {}, 20000, 64);
    check(long_reply.refusal == Refusal::None, "a long reply admitted with a part reserved");
    check(run(grown, long_reply.sequence, ga, 0, 512, 60), "the reserved part runs");
    auto beside = grown.admit(prompt(1000, 41), {}, {}, 20000, 64);
    check(beside.refusal == Refusal::None, "a second admitted beside it (342 pages each)");
    check(grown.grow(long_reply.sequence, 1064 + 7936), "growth the pool funds (125 pages more)");
    grown.verify();
    check(!grown.grow(long_reply.sequence, 9000 + 2048), "growth past the pool refused");
    grown.verify();
    grown.release(beside.sequence);
    grown.verify();
    check(grown.grow(long_reply.sequence, 9000 + 2048), "the same growth once room frees");
    grown.verify();
    grown.release(long_reply.sequence);
    grown.verify();
}

// The owner's workload: several long conversations read one after another in
// a pool the size of the 3090 Ti's (8523 pages), each replying, then each
// coming back for its next turn. Every one must find its history cached:
// after its reply (the next turn carries the reply as generated), and at its
// prompt's end (a reply the next turn renders differently). With one LRU tier
// each long prompt's passed sliding pages pushed the others out; with a
// reply's passed pages warm, the last conversation's 20K-token reply (a long
// thinking answer) would push them out of the warm tier.
void conversations() {
    KvLimits limits;
    limits.pages = 8523;
    limits.slots = 32;
    limits.context = 65536;
    limits.step_tokens = 2048;
    KvManager kv(limits);
    const std::size_t lengths[] = {19298, 26745, 28663, 21833, 8000};
    const std::int64_t replies[] = {500, 500, 500, 500, 20000};
    constexpr std::size_t kConversations = 5;
    std::vector<std::vector<std::int32_t>> prompts, after_reply;
    std::int64_t warm_bound = 0;
    for (std::size_t c = 0; c < kConversations; ++c) {
        prompts.push_back(prompt(lengths[c], static_cast<std::int32_t>(500 + c)));
        auto r = kv.admit(prompts[c], {}, {}, replies[c]);
        check(r.refusal == Refusal::None && r.cached_tokens == 0, "conversation " + std::to_string(c) + " admitted cold");
        check(run(kv, r.sequence, prompts[c], 0, 2048, replies[c]), "conversation " + std::to_string(c) + " read and replied");
        auto t = prompts[c];
        for (std::int64_t g = 0; g < replies[c]; ++g) t.push_back(static_cast<std::int32_t>(1000 + g));   // what run() generated
        after_reply.push_back(t);
        kv.release(r.sequence);
        kv.verify();
        // Warm: its global pages, and in each sliding group the union of the
        // windows ending at its prompt's end and at its end, and for a prompt
        // whose length is a multiple of the global page (the 8,000) the 4
        // pages a group of the window it is sent again at, a page before.
        const std::int64_t window = limits.window / 16;
        const std::int64_t p_end = static_cast<std::int64_t>(lengths[c]) / 64 * 64;
        const std::int64_t c_end = static_cast<std::int64_t>(t.size()) / 64 * 64;
        const std::int64_t resend = lengths[c] % 64 == 0 ? 4 : 0;
        warm_bound += static_cast<std::int64_t>(t.size()) / 64 + 1
                    + 5 * (window + std::min(window, (c_end - p_end) / 16) + resend);
    }
    const auto st = kv.stats();
    check(st.warm <= warm_bound, "the warm tier holds only global pages and reuse windows: " + std::to_string(st.warm)
          + " pages, bound " + std::to_string(warm_bound));
    for (std::size_t c = 0; c < kConversations; ++c) {
        auto next = after_reply[c];
        const auto message = prompt(200, static_cast<std::int32_t>(600 + c));
        next.insert(next.end(), message.begin(), message.end());
        const auto want = static_cast<std::int64_t>(after_reply[c].size()) / 64 * 64;
        auto r = kv.admit(next, {}, {}, 10);
        check(r.refusal == Refusal::None && r.cached_tokens >= want,
              "conversation " + std::to_string(c) + "'s next turn resumes after its reply: cached "
              + std::to_string(r.cached_tokens) + " of " + std::to_string(want));
        kv.release(r.sequence);
        kv.verify();

        auto branch = prompts[c];
        const auto other_reply = prompt(300, static_cast<std::int32_t>(700 + c));
        branch.insert(branch.end(), other_reply.begin(), other_reply.end());
        const auto want_branch = static_cast<std::int64_t>(prompts[c].size()) / 64 * 64;
        r = kv.admit(branch, {}, {}, 10);
        check(r.refusal == Refusal::None && r.cached_tokens >= want_branch,
              "conversation " + std::to_string(c) + " re-rendered resumes at its prompt's end: cached "
              + std::to_string(r.cached_tokens) + " of " + std::to_string(want_branch));
        kv.release(r.sequence);
        kv.verify();
    }
    // The turns above were admitted and released without reading: they
    // matched windows already warm and warmed nothing new (released inside
    // their prompts).
    check(kv.stats().warm <= warm_bound, "after the next turns the warm tier is unchanged in bound: "
          + std::to_string(kv.stats().warm) + " pages, bound " + std::to_string(warm_bound));
}

// The same prompts sent again, the engine bench's shape: four 32,000-token
// prompts (a multiple of the global page) and a 32,040-token one read one
// after another in the 3090 Ti's pool, then all five sent again together.
// Each 32,000 resumes at 31,936 (its last token is read again): the window
// ending there, from 30,912, is the end's (warm, from 30,976) and 4 pages a
// group before it, warm as the end's is (and so written back to RAM). The
// 32,040 resumes at its end's window, 32,000, nothing more of its own. Warm:
// 500 global pages and 320 a prompt, and 20 for each 32,000; nothing tepid.
// (The end's window alone kept, those 4 pages a group were cold and went
// with the next long read: the first three were read whole, cached 0, and
// the 4-conversation sweep at 32,000 timed nothing. Run against this test.)
void resends() {
    KvLimits limits;
    limits.pages = 8523;
    limits.slots = 32;
    limits.context = 65536;
    limits.step_tokens = 2048;
    KvManager kv(limits);
    const std::size_t lengths[] = {32000, 32000, 32000, 32000, 32040};
    const std::int64_t want[] = {31936, 31936, 31936, 31936, 32000};
    std::vector<std::vector<std::int32_t>> prompts;
    for (std::size_t c = 0; c < std::size(lengths); ++c) {
        prompts.push_back(prompt(lengths[c], static_cast<std::int32_t>(800 + c)));
        auto r = kv.admit(prompts.back(), {}, {}, 1);
        check(r.refusal == Refusal::None && run(kv, r.sequence, prompts.back(), 0, 2048, 0),
              "resend: prompt " + std::to_string(c) + " read");
        kv.release(r.sequence);
        kv.verify();
    }
    check(kv.stats().warm == 5 * (500 + 320) + 4 * 20 && kv.stats().tepid == 0,
          "resend: warm " + std::to_string(kv.stats().warm) + " (want 4,180), tepid " + std::to_string(kv.stats().tepid)
          + " (want 0)");
    std::vector<int> live;
    for (std::size_t c = 0; c < prompts.size(); ++c) {
        auto r = kv.admit(prompts[c], {}, {}, 300);
        check(r.refusal == Refusal::None && r.cached_tokens == want[c], "resend: prompt " + std::to_string(c)
              + " sent again resumes at " + std::to_string(want[c]) + ": cached " + std::to_string(r.cached_tokens));
        if (r.refusal == Refusal::None) live.push_back(r.sequence);
    }
    kv.verify();
    for (int s : live) kv.release(s);
    kv.verify();
}

// The bot's prompts end with system turns of its own after the history (its
// reminder, a notice), so its next turn shares a prompt only up to where the
// first of them begins, its reply's turn there instead. A 6,000-token history,
// its reminder's turn from 6,000 (resuming at 5,952, a global page short of
// the 6,016 its 6,040-token prompt ends at: its window holds 4 pages a group
// the end's does not), a 1,500-token reply passing that point, then another
// conversation's read filling the pool: the next turn must still resume at
// 5,952 (the rule before 21973e99, the windows at the prompt's end and after
// the reply warm, found 0: run against this test). That window is warm (117
// global pages + 320); the windows at the prompt's end and after the reply
// are tepid (20 + 320: kept after every cold page, for a client that goes on
// after the reply). Then the other shapes: a client that keeps its system
// turn and goes on after the reply resumes there under cold pressure; a
// prompt ending with a user turn (no generation prompt) and one whose system
// run is longer than the scan are plain prompts (nothing tepid); a parked
// reply's window at its end is warm, and it resumes there.
void bot_layout() {
    KvLimits limits;
    limits.pages = 3000;
    limits.slots = 8;
    limits.context = 65536;
    limits.step_tokens = 2048;
    constexpr std::int32_t kNewline = 107, kRoleUser = 2364;
    const std::vector<std::int32_t> reminder_text = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
                                                     26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42};
    auto turn = [&](std::vector<std::int32_t>& t, std::int32_t role, const std::vector<std::int32_t>& body) {
        t.push_back(kTurn);
        t.push_back(role);
        t.push_back(kNewline);
        t.insert(t.end(), body.begin(), body.end());
        t.push_back(kTurnEnd);
        t.push_back(kNewline);
    };
    auto reply_turn = [&](std::vector<std::int32_t>& t) { t.insert(t.end(), {kTurn, kRoleModel, kNewline}); };
    const auto history = prompt(6000, 900);
    auto a = history;
    turn(a, kRoleSystem, reminder_text);
    reply_turn(a);
    check(a.size() == 6040, "the bot-shaped prompt is 6,040 tokens, got " + std::to_string(a.size()));
    {
        KvManager kv(limits);
        auto r = kv.admit(a, {}, {}, 1500);
        check(r.refusal == Refusal::None && r.cached_tokens == 0, "bot-shaped conversation admitted cold");
        check(run(kv, r.sequence, a, 0, 2048, 1500), "bot-shaped conversation read and replied");
        kv.release(r.sequence);
        kv.verify();
        check(kv.stats().warm == 117 + 320 && kv.stats().tepid == 20 + 320,
              "a prompt ending with system turns: warm " + std::to_string(kv.stats().warm) + " (want 437), tepid "
              + std::to_string(kv.stats().tepid) + " (want 340)");

        const auto other = prompt(8000, 901);
        auto ro = kv.admit(other, {}, {}, 10);
        check(ro.refusal == Refusal::None, "the other conversation admitted");
        check(run(kv, ro.sequence, other, 0, 2048, 10), "the other conversation read");
        kv.release(ro.sequence);
        kv.verify();

        // The next turn: the history, the reply as the bot stores it, the new
        // message, the reminder again.
        auto next = history;
        turn(next, kRoleModel, prompt(1400, 902));
        turn(next, kRoleUser, prompt(200, 903));
        turn(next, kRoleSystem, reminder_text);
        reply_turn(next);
        r = kv.admit(next, {}, {}, 10);
        check(r.refusal == Refusal::None && r.cached_tokens == 5952, "the bot's next turn resumes where its history "
              "ended: cached " + std::to_string(r.cached_tokens) + " of 5952");
        kv.release(r.sequence);
        kv.verify();
    }
    {
        // A client keeping a system note in its history: 3,000 tokens, the
        // note, its reply (500) carried as generated, then a user turn. In
        // 1,500 pages (admission funding 180 of them as the chunk reserve, none
        // taken from the free list) its 1,160 cached (375 warm, 180
        // tepid, 605 cold) leave 340 free; another conversation's 3,100-token
        // read takes 1,019 pages, 679 evicted: the 605 cold first, then that
        // read's own passed pages, not the tepid window after the reply.
        // (Cold, as before d0f4d5ae, those pages were older than the read's
        // own and went: cached 2,944. Run against this test.)
        KvLimits small = limits;
        small.pages = 1500;
        small.step_tokens = 512;
        KvManager kv(small);
        auto b = prompt(3000, 910);
        turn(b, kRoleSystem, reminder_text);
        reply_turn(b);
        auto r = kv.admit(b, {}, {}, 500);
        check(r.refusal == Refusal::None && run(kv, r.sequence, b, 0, 512, 500), "a kept system note read and replied");
        kv.release(r.sequence);
        kv.verify();
        check(kv.stats().tepid == 20 + 160, "its windows at the prompt's end and after the reply are tepid: "
              + std::to_string(kv.stats().tepid) + " pages, want 180");
        check(kv.stats().evictable == 1160 && kv.stats().warm == 375 && kv.stats().free == 340,
              "the kept note's pool: " + std::to_string(kv.stats().evictable) + " cached (want 1,160), "
              + std::to_string(kv.stats().warm) + " warm (375), " + std::to_string(kv.stats().free) + " free (340)");
        const auto other = prompt(3100, 911);
        auto ro = kv.admit(other, {}, {}, 1);
        check(ro.refusal == Refusal::None && run(kv, ro.sequence, other, 0, 512, 1), "the other read beside it");
        kv.release(ro.sequence);
        kv.verify();
        auto next = b;
        for (std::int64_t g = 0; g < 500; ++g) next.push_back(static_cast<std::int32_t>(1000 + g));   // as run() generated
        next.insert(next.end(), {kTurnEnd, kNewline});
        turn(next, kRoleUser, prompt(100, 912));
        reply_turn(next);
        r = kv.admit(next, {}, {}, 10);
        check(r.refusal == Refusal::None && r.cached_tokens == 3520, "a kept system note's next turn resumes after its "
              "reply: cached " + std::to_string(r.cached_tokens) + " of 3520");
        kv.release(r.sequence);
        kv.verify();
    }
    {
        // Plain prompts: the last turn a user's (no generation prompt), and a
        // system run past the scan (a 9,005-token system turn, then the
        // reminder's: the scan sees the reminder but not where the run
        // began; before d0f4d5ae it took the reminder's start: 20 tepid, run
        // against this test). Both windows warm, none tepid.
        KvManager kv(limits);
        auto c = prompt(3000, 920);
        turn(c, kRoleSystem, reminder_text);
        turn(c, kRoleUser, prompt(40, 921));
        auto r = kv.admit(c, {}, {}, 500);
        check(r.refusal == Refusal::None && run(kv, r.sequence, c, 0, 2048, 500), "a prompt ending with a user turn ran");
        kv.release(r.sequence);
        kv.verify();
        check(kv.stats().tepid == 0, "a prompt ending with a user turn has nothing tepid: "
              + std::to_string(kv.stats().tepid));
        auto d = prompt(1000, 922);
        turn(d, kRoleSystem, prompt(9000, 923));
        turn(d, kRoleSystem, reminder_text);
        reply_turn(d);
        r = kv.admit(d, {}, {}, 10);
        check(r.refusal == Refusal::None && run(kv, r.sequence, d, 0, 2048, 10), "a long system run ran");
        kv.release(r.sequence);
        kv.verify();
        check(kv.stats().tepid == 0, "a system run past the scan is a plain prompt: " + std::to_string(kv.stats().tepid)
              + " tepid");
    }
    {
        // Parked (the engine releases a reply it parks with `parked`): the
        // window at its end is warm too (757 = 117 + 320 + 320; tepid only
        // the prompt end's 20), and it comes back for all it committed
        // after another conversation's 7,100-token read took 1,803 of the
        // pool's pages beyond the 528 free: the 1,695 cold, then that read's
        // own. (Cold, as before d0f4d5ae, the window went: cached 5,952,
        // run against this test.)
        KvLimits parking = limits;
        parking.step_tokens = 512;
        KvManager kv(parking);
        auto r = kv.admit(a, {}, {}, 1500);
        check(r.refusal == Refusal::None && run(kv, r.sequence, a, 0, 512, 1500), "the reply to park ran");
        kv.release(r.sequence, true);
        kv.verify();
        check(kv.stats().warm == 757 && kv.stats().tepid == 20, "a parked reply's end is warm: warm "
              + std::to_string(kv.stats().warm) + " (want 757), tepid " + std::to_string(kv.stats().tepid) + " (want 20)");
        check(kv.stats().evictable == 2472 && kv.stats().free == 528, "the parked reply's pool: "
              + std::to_string(kv.stats().evictable) + " cached (want 2,472), " + std::to_string(kv.stats().free) + " free (528)");
        const auto other = prompt(7100, 930);
        auto ro = kv.admit(other, {}, {}, 1);
        check(ro.refusal == Refusal::None && run(kv, ro.sequence, other, 0, 512, 1), "another read beside the parked reply");
        kv.release(ro.sequence);
        kv.verify();
        auto back = a;
        for (std::int64_t g = 0; g < 1500; ++g) back.push_back(static_cast<std::int32_t>(1000 + g));
        r = kv.admit(back, {}, {}, 100);
        check(r.refusal == Refusal::None && r.cached_tokens == 7488, "the parked reply resumes at its end: cached "
              + std::to_string(r.cached_tokens) + " of 7488");
        kv.release(r.sequence);
        kv.verify();
    }
    {
        // Sent again, with a long system run and a length that is a multiple
        // of the global page: a 6,472-token history, 1,200 tokens of system
        // turn, the reply's turn: 7,680 tokens. It resumes at 7,616, the
        // window from 6,592 (pages 412-475), which neither the warm window
        // where the run begins (6,464: pages 340-403) nor the tepid one at
        // its end (416-479) holds whole: those 4 pages a group are tepid, as
        // its end's window (not warm: what pins the trailing-system branch).
        // Warm 440 (120 global + 320), tepid 340 (320 + 20). After another
        // conversation's 8,000-token read takes the cold pages, the retry
        // resumes at 7,616. (With no resend window, before ab008fe8, the 4
        // pages were cold, went with that read, and it resumed at 6,464. Run
        // against this test.)
        KvManager kv(limits);
        auto e = prompt(6472, 940);
        turn(e, kRoleSystem, prompt(1200, 941));
        reply_turn(e);
        check(e.size() == 7680, "the long-run prompt is 7,680 tokens, got " + std::to_string(e.size()));
        auto r = kv.admit(e, {}, {}, 1);
        check(r.refusal == Refusal::None && run(kv, r.sequence, e, 0, 2048, 0), "the long-run prompt read");
        kv.release(r.sequence);
        kv.verify();
        check(kv.stats().warm == 440 && kv.stats().tepid == 340, "the long-run prompt: warm "
              + std::to_string(kv.stats().warm) + " (want 440), tepid " + std::to_string(kv.stats().tepid) + " (want 340)");
        const auto other = prompt(8000, 942);
        auto ro = kv.admit(other, {}, {}, 1);
        check(ro.refusal == Refusal::None && run(kv, ro.sequence, other, 0, 2048, 1), "a read beside the long-run prompt");
        kv.release(ro.sequence);
        kv.verify();
        r = kv.admit(e, {}, {}, 10);
        check(r.refusal == Refusal::None && r.cached_tokens == 7616, "the long-run prompt sent again resumes at 7,616: "
              "cached " + std::to_string(r.cached_tokens));
        kv.release(r.sequence);
        kv.verify();
    }
}

// A cached prefix's sliding window, pinned at admission, counts against the
// sequence's own sliding limit (credited) instead of beside it: a 300-token
// conversation back for its turn (64 reserved for the reply) pins 4 global
// and 80 sliding pages and is charged for 42 more (2 global; 120 sliding
// less the 80), not 122. Two on the same prefix: the second pins pages the
// first holds, credited to it: their credits are revoked (the window shared,
// each limit counts it: 122 and 122), and none comes back when the first
// ends. And 16 such conversations (distinct prefixes) fit a pool of 2,300
// pages where 10 did: the (k+1)-th is funded while 2300 - 84 (k + 1) >= 42 k
// + 180 + 42, k to 15, where 122 k + 180 + 122 stopped it at 9 (180: the
// chunk reserve).
void window_credits() {
    KvLimits limits;
    limits.pages = 2300;
    limits.slots = 32;
    limits.step_tokens = 512;   // a chunk reserve of 180
    KvManager kv(limits);
    std::vector<std::vector<std::int32_t>> turns;
    for (int c = 0; c < 16; ++c) {
        turns.push_back(prompt(300, 500 + c));
        const auto r = kv.admit(turns.back(), {}, {}, 64);
        check(r.refusal == Refusal::None, "credits: a first turn read cold");
        check(run(kv, r.sequence, turns.back(), 0, 512, 64), "credits: the first turn runs");
        kv.release(r.sequence);
        kv.verify();
    }
    // One alone: its outstanding charge is 42.
    auto one = kv.admit(turns[0], {}, {}, 64);
    check(one.refusal == Refusal::None && one.cached_tokens == 256, "credits: the second turn finds 256 tokens");
    check(kv.stats().outstanding == 42, "credits: charged 42 pages ahead, not 122; got "
          + std::to_string(kv.stats().outstanding));
    kv.verify();
    // A second on the same prefix: the window shared, no credit for either.
    auto two = kv.admit(turns[0], {}, {}, 64);
    check(two.refusal == Refusal::None, "credits: a second on the same prefix");
    check(kv.stats().outstanding == 122 + 122, "credits: the first's revoked, the second credited none; got "
          + std::to_string(kv.stats().outstanding));
    kv.verify();
    check(run(kv, one.sequence, turns[0], 256, 512, 64), "credits: the first runs");
    kv.release(one.sequence);
    kv.verify();
    check(kv.stats().outstanding == 122, "credits: the second's charge as admitted once the first ends; got "
          + std::to_string(kv.stats().outstanding));
    check(run(kv, two.sequence, turns[0], 256, 512, 64), "credits: the second runs");
    kv.release(two.sequence);
    kv.verify();
    check(kv.stats().outstanding == 0, "credits: nothing outstanding once both end");
    // Sixteen at once.
    std::vector<int> live;
    for (const auto& t : turns) {
        const auto r = kv.admit(t, {}, {}, 64);
        kv.verify();
        if (r.refusal != Refusal::None) break;
        live.push_back(r.sequence);
    }
    check(live.size() == turns.size(), "credits: 16 warm conversations admitted (10 without), got "
          + std::to_string(live.size()));
    for (std::size_t i = 0; i < live.size(); ++i)
        check(run(kv, live[i], turns[i], 256, 512, 64), "credits: every admitted conversation completes");
    for (int s : live) kv.release(s);
    kv.verify();
    check(kv.stats().held == 0, "credits: everything released");
}

// The first prompt chunks after cached prefixes whose whole windows are
// credited (5 x 64 pages each): the window's pages a chunk passes stay held
// until the next step, past the limit the credits shortened, so they are the
// chunk reserve's. The prefix ends on a page (a multiple of 64), so a chunk
// of C tokens takes 5 ceil(C/16) sliding pages (no part-filled page before
// it: chunk_reserve's + 1 a group is for a chunk that starts inside one) and
// global pages within the limit's global part; the limit's sliding part is
// 5. So a chunk is at most 5 ceil(C/16) - 5 over its limit, and chunks whose
// C sum to a step's tokens at most 5 (ceil(step/16) - 1) together, within
// the reserve's 5 (ceil(step/16) + 4) however many they are, once each
// earlier step's chunks are let go (a sequence's by its own next prepare or
// its release: one neither prepared again nor released keeps its overflow,
// and a later chunk is then read shorter). Here a step of 512 (a reserve of
// 180), each sequence's prompt 2,048 cached + 300 (600 the last) and 16 to
// reply, so limits of 10 (15): eight reading 64 each (21 pages, 11 over:
// 88), two reading 256 (84, 74 over: 148), one reading 512 alone (168, 153
// over). The 11 prefixes are 7,392 pages of the 9,000; a turn takes 105
// more over its run (205 the last), checked free before each step, so
// nothing is evicted.
void credited_chunks() {
    KvLimits limits;
    limits.pages = 9000;
    limits.slots = 8;
    limits.step_tokens = 512;
    KvManager kv(limits);
    std::vector<std::vector<std::int32_t>> turns;   // (distinct prefixes: none shares a page)
    for (int c = 0; c < 11; ++c) {
        auto first = prompt(2048, 900 + c);
        const auto r = kv.admit(first, {}, {}, 16);
        check(r.refusal == Refusal::None && run(kv, r.sequence, first, 0, 512, 0), "chunks: a 2,048-token prefix read");
        kv.release(r.sequence);
        kv.verify();
        const auto more = prompt(c < 10 ? 300 : 600, 950 + c);
        first.insert(first.end(), more.begin(), more.end());
        turns.push_back(first);
    }
    // One step's first chunks, `chunk` tokens each, of turns [from, from +
    // count): every prepare funded; the outstanding charge before (every
    // window credited) and the reserve left after, exactly.
    // The pages a turn takes over its run past its 2,048 cached: every
    // group's pages to its end (prompt and reply) less the prefix's.
    auto turn_pages = [](std::size_t prompt_tokens) {
        const auto end = static_cast<std::int64_t>(prompt_tokens) + 16;
        std::int64_t pages = 0;
        for (int g = 0; g < kGroups; ++g) pages += (end + page_tokens(g) - 1) / page_tokens(g) - 2048 / page_tokens(g);
        return pages;
    };
    check(turn_pages(turns[0].size()) == 105 && turn_pages(turns[10].size()) == 205, "chunks: turns of 105 and 205 pages");
    auto step = [&](std::size_t from, std::size_t count, std::int64_t chunk, std::int64_t limit, std::int64_t over) {
        // (taken from the free list first: room for every turn, no eviction)
        std::int64_t needed = 0;
        for (std::size_t c = from; c < from + count; ++c) needed += turn_pages(turns[c].size());
        check(kv.stats().free >= needed, "chunks: free pages for the step's turns");
        std::vector<int> live;
        for (std::size_t c = from; c < from + count; ++c) {
            const auto r = kv.admit(turns[c], {}, {}, 16);
            check(r.refusal == Refusal::None && r.cached_tokens == 2048, "chunks: a warm admission");
            live.push_back(r.sequence);
        }
        kv.verify();
        check(kv.stats().outstanding == static_cast<std::int64_t>(count) * limit,
              "chunks: every window credited, " + std::to_string(count * static_cast<std::size_t>(limit))
              + " outstanding; got " + std::to_string(kv.stats().outstanding));
        for (const int s : live)
            check(kv.prepare(s, 2048, 2048 + chunk), "chunks: a " + std::to_string(chunk) + "-token first chunk funded");
        kv.verify();
        const auto left = KvManager::chunk_reserve(limits.step_tokens) - static_cast<std::int64_t>(count) * over;
        check(kv.stats().reserve == left, "chunks: " + std::to_string(left) + " of the reserve left; got "
              + std::to_string(kv.stats().reserve));
        for (std::size_t i = 0; i < live.size(); ++i) {
            const auto& t = turns[from + i];
            kv.commit(live[i], std::span<const std::int32_t>(t).first(static_cast<std::size_t>(2048 + chunk)));
            check(run(kv, live[i], t, 2048 + chunk, 512, 16), "chunks: the rest runs");
            kv.release(live[i]);
            kv.verify();
        }
    };
    check(KvManager::chunk_reserve(limits.step_tokens) == 180, "chunks: a reserve of 180");
    step(0, 8, 64, 10, 11);
    step(8, 2, 256, 10, 74);
    step(10, 1, 512, 15, 153);
}

// Refusals happen exactly when the pages are spoken for, and never later.
void capacity() {
    KvLimits limits;
    limits.pages = 1500;
    limits.slots = 64;
    limits.step_tokens = 256;
    KvManager kv(limits);
    std::vector<int> live;
    for (int i = 0;; ++i) {
        const auto p = prompt(4000, 100 + i);
        auto r = kv.admit(p, {}, {}, 200);
        kv.verify();
        if (r.refusal != Refusal::None) {
            check(r.refusal == Refusal::Pages, "capacity refusal is for pages");
            break;
        }
        live.push_back(r.sequence);
        check(run(kv, r.sequence, p, 0, 256, 200), "every admitted sequence completes");
    }
    check(!live.empty(), "something fits");
    for (int s : live) kv.release(s);
    kv.verify();
}

void random_rounds(int rounds) {
    std::mt19937 rng(12345);
    KvLimits limits;
    limits.pages = 3000;
    limits.slots = 8;
    limits.step_tokens = 512;
    KvManager kv(limits);
    std::vector<std::vector<std::int32_t>> history;
    struct Live { int seq; std::vector<std::int32_t> tokens; std::int64_t at; std::int64_t left; };
    std::vector<Live> live;
    for (int round = 0; round < rounds; ++round) {
        const int op = static_cast<int>(rng() % 4);
        if (op == 0 || live.empty()) {
            std::vector<std::int32_t> p;
            if (!history.empty() && rng() % 2) {
                p = history[rng() % history.size()];
                p.resize(std::min<std::size_t>(p.size(), 64 + rng() % (p.size() + 1)));
            }
            const auto more = prompt(1 + rng() % 2500, static_cast<std::int32_t>(rng() % 1000));
            p.insert(p.end(), more.begin(), more.end());
            const std::int64_t max_new = 1 + static_cast<std::int64_t>(rng() % 300);
            const auto r = kv.admit(p, {}, {}, max_new);
            kv.verify();
            if (r.refusal == Refusal::None) live.push_back({r.sequence, p, r.cached_tokens, max_new});
        } else if (op == 3) {
            const auto i = rng() % live.size();
            kv.release(live[i].seq);
            kv.verify();
            history.push_back(live[i].tokens);
            live.erase(live.begin() + static_cast<std::ptrdiff_t>(i));
        } else {
            auto& l = live[rng() % live.size()];
            const auto n = static_cast<std::int64_t>(l.tokens.size());
            if (l.at < n) {
                const auto c = std::min<std::int64_t>(n - l.at, 1 + rng() % 512);
                if (kv.prepare(l.seq, l.at, l.at + c)) {
                    kv.commit(l.seq, std::span<const std::int32_t>(l.tokens).first(static_cast<std::size_t>(l.at + c)));
                    l.at += c;
                }
            } else if (l.left > 0) {
                check(kv.prepare(l.seq, n, n + 1), "a decode step of an admitted sequence is always funded");
                l.tokens.push_back(static_cast<std::int32_t>(rng() % 250000));
                kv.commit(l.seq, l.tokens);
                l.at = n + 1;
                --l.left;
            }
            kv.verify();
        }
    }
    for (const auto& l : live) kv.release(l.seq);
    kv.verify();
    const auto st = kv.stats();
    check(st.held == 0 && st.live == 0, "everything released");
}

// The write-back thread's work, done here: every page queued copied to
// "RAM" in segments of at most 64 (kept alive by `owner`), each segment's
// pages noted in `segments`.
using Segments = std::vector<std::pair<std::uint64_t, std::vector<std::pair<int, Digest>>>>;
void write_back(KvManager& kv, const std::shared_ptr<int>& owner, Segments& segments) {
    for (;;) {
        const auto candidates = kv.take_writebacks(64);
        if (candidates.empty()) break;
        const auto batch = kv.claim_writebacks(candidates);
        check(batch.size() == candidates.size(), "tier: every candidate claimed (nothing changed between)");
        std::vector<std::pair<int, Digest>> meta;
        for (const auto& w : batch) {
            kv.copied(w.page);
            meta.emplace_back(w.group, w.key);
        }
        const auto id = static_cast<std::uint64_t>(segments.size() + 1);
        kv.finish_writebacks(batch, id, owner);
        segments.emplace_back(id, std::move(meta));
        kv.verify();
    }
}

// The CPU tier (§5.4): a conversation's warm pages written back to "RAM"
// (a segment kept alive here), pushed off the card by others, then matched
// again from RAM: its whole prefix, the pages the card lacks restored;
// read on from there like any cached prefix. Once its segments are gone the
// match is only what the card still holds.
void host_tier() {
    KvLimits limits;
    limits.pages = 2000;   // a 3,000-token conversation holds 47 global pages and 5 x 65 of its last window
    limits.slots = 8;
    KvManager kv(limits);
    kv.enable_host_tier();
    const auto conversation = prompt(3000, 77);
    const auto a = kv.admit(conversation, {}, {}, 16);
    check(a.refusal == Refusal::None, "tier: the conversation is admitted");
    check(run(kv, a.sequence, conversation, 0, 1024, 0), "tier: the conversation is read");
    kv.release(a.sequence);
    kv.verify();
    const auto owner = std::make_shared<int>(0);
    Segments segments;
    write_back(kv, owner, segments);
    check(!segments.empty(), "tier: warm pages written back");
    for (int k = 0; k < 10; ++k) {
        const auto other = prompt(3000, 100 + k);
        const auto o = kv.admit(other, {}, {}, 16);
        check(o.refusal == Refusal::None, "tier: another conversation is admitted");
        check(run(kv, o.sequence, other, o.cached_tokens, 1024, 0), "tier: another conversation is read");
        kv.release(o.sequence);
        kv.verify();
    }
    const auto b = kv.admit(conversation, {}, {}, 16);
    check(b.refusal == Refusal::None && b.cached_tokens == 2944,
          "tier: the conversation matched again, its whole prefix (" + std::to_string(b.cached_tokens) + " of 2944)");
    const auto restores = kv.take_restores();
    check(!restores.empty(), "tier: pages restored from RAM (" + std::to_string(restores.size()) + ")");
    kv.verify();
    kv.restored(restores);
    kv.verify();
    check(run(kv, b.sequence, conversation, b.cached_tokens, 1024, 4), "tier: read on from the restored prefix");
    kv.release(b.sequence);
    kv.verify();
    // A restore asked for and its sequence gone before it was copied: never copied.
    for (int k = 0; k < 10; ++k) {
        const auto other = prompt(3000, 200 + k);
        const auto o = kv.admit(other, {}, {}, 16);
        if (o.refusal == Refusal::None) {
            (void)run(kv, o.sequence, other, o.cached_tokens, 1024, 0);
            kv.release(o.sequence);
        }
    }
    const auto c = kv.admit(conversation, {}, {}, 16);
    check(c.refusal == Refusal::None, "tier: the conversation is admitted again");
    if (c.refusal == Refusal::None) kv.release(c.sequence);
    check(kv.take_restores().empty(), "tier: a released sequence's restores are dropped");
    kv.verify();
    // Its segments gone: the conversation matches only what the card holds.
    for (const auto& [id, meta] : segments) kv.forget_host(id, meta);
    check(kv.stats().host_pages == 0, "tier: forgotten pages leave the index");
    for (int k = 0; k < 10; ++k) {
        const auto other = prompt(3000, 300 + k);
        const auto o = kv.admit(other, {}, {}, 16);
        if (o.refusal == Refusal::None) {
            (void)run(kv, o.sequence, other, o.cached_tokens, 1024, 0);
            kv.release(o.sequence);
        }
    }
    const auto d = kv.admit(conversation, {}, {}, 16);
    check(d.refusal == Refusal::None && kv.take_restores().empty(), "tier: nothing restored once the segments are gone");
    if (d.refusal == Refusal::None) kv.release(d.sequence);
    kv.verify();
}

// The same prompt sent again after the card's pool turned over, its length a
// multiple of the global page (3,008): it resumes at 2,944, whose window
// starts 4 pages a group before the end's. Those are warm as the end's
// window is, so written back, and the retry finds its whole prefix in RAM.
// (Tepid, as 67d4fb47 made them, they never reached RAM and went with the
// card's pool behind ten others' reads, warm 366 pages each in 2,000: the
// retry matched nothing, cached 0, nothing restored. Run against this test.)
void host_tier_resend() {
    KvLimits limits;
    limits.pages = 2000;
    limits.slots = 8;
    KvManager kv(limits);
    kv.enable_host_tier();
    const auto owner = std::make_shared<int>(0);
    Segments segments;
    const auto conversation = prompt(3008, 78);
    const auto a = kv.admit(conversation, {}, {}, 1);
    check(a.refusal == Refusal::None && run(kv, a.sequence, conversation, 0, 1024, 0), "tier resend: the prompt is read");
    kv.release(a.sequence);
    kv.verify();
    write_back(kv, owner, segments);
    for (int k = 0; k < 10; ++k) {
        const auto other = prompt(3000, 400 + k);
        const auto o = kv.admit(other, {}, {}, 16);
        check(o.refusal == Refusal::None && run(kv, o.sequence, other, o.cached_tokens, 1024, 0),
              "tier resend: another conversation is read");
        kv.release(o.sequence);
        kv.verify();
    }
    const auto b = kv.admit(conversation, {}, {}, 16);
    check(b.refusal == Refusal::None && b.cached_tokens == 2944,
          "tier resend: the prompt sent again resumes at 2,944 (" + std::to_string(b.cached_tokens) + ")");
    // (every page of it from RAM: 46 global and the window from 1,920, pages
    // 120-183, in each of 5 groups: none was left on the card, so its 4 pages
    // a group before the end's window came back from RAM, not the card. The
    // card evicts by heat, then age (evict_key): its warm pages, the oldest,
    // went before the others' 3,660)
    const auto restores = kv.take_restores();
    check(restores.size() == 46 + 5 * 64, "tier resend: 366 pages restored from RAM, got "
          + std::to_string(restores.size()));
    kv.restored(restores);
    kv.verify();
    if (b.refusal == Refusal::None) kv.release(b.sequence);
    kv.verify();
}

}  // namespace

int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::stoi(argv[1]) : 20000;
    try {
        scripted();
        conversations();
        resends();
        bot_layout();
        window_credits();
        credited_chunks();
        capacity();
        host_tier();
        host_tier_resend();
        random_rounds(rounds);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "ok", failures);
    return failures ? 1 : 0;
}
