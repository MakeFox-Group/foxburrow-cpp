#include "foxburrow/gemma3_tokenizer.hpp"

#include "foxburrow/safetensors.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <queue>
#include <stdexcept>

namespace foxburrow {
namespace {

constexpr const char* kSpaceMarker = "\xe2\x96\x81";  // U+2581 "▁"

// ---------------------------------------------------------------------------
// Minimal protobuf wire reader. We need four fields out of a ModelProto and
// pulling in libprotobuf for that would be a heavy dependency for ~60 lines.
// ---------------------------------------------------------------------------
struct WireReader {
    const uint8_t* p;
    const uint8_t* end;

    bool done() const { return p >= end; }

    uint64_t varint() {
        uint64_t r = 0;
        int shift = 0;
        while (p < end) {
            const uint8_t b = *p++;
            r |= static_cast<uint64_t>(b & 0x7f) << shift;
            if (!(b & 0x80)) return r;
            shift += 7;
            if (shift > 63) throw std::runtime_error("spiece: varint overflow");
        }
        throw std::runtime_error("spiece: truncated varint");
    }

    // Returns {field_number, wire_type}.
    std::pair<uint32_t, uint32_t> key() {
        const uint64_t k = varint();
        return {static_cast<uint32_t>(k >> 3), static_cast<uint32_t>(k & 7)};
    }

    std::pair<const uint8_t*, std::size_t> bytes() {
        const uint64_t n = varint();
        if (static_cast<std::size_t>(end - p) < n) throw std::runtime_error("spiece: truncated blob");
        const uint8_t* s = p;
        p += n;
        return {s, static_cast<std::size_t>(n)};
    }

    float fixed32() {
        if (end - p < 4) throw std::runtime_error("spiece: truncated fixed32");
        float f;
        std::memcpy(&f, p, 4);
        p += 4;
        return f;
    }

    // Skip a field we do not care about.
    void skip(uint32_t wire_type) {
        switch (wire_type) {
            case 0: varint(); break;
            case 1: p += 8; break;
            case 2: bytes(); break;
            case 5: p += 4; break;
            default: throw std::runtime_error("spiece: bad wire type");
        }
        if (p > end) throw std::runtime_error("spiece: overrun");
    }
};

// Length in bytes of the UTF-8 sequence starting with `b`. Malformed leading
// bytes are treated as length 1 so encoding always terminates; byte fallback
// then emits them individually, which is what SentencePiece does too.
inline std::size_t utf8_len(uint8_t b) {
    if (b < 0x80) return 1;
    if ((b & 0xe0) == 0xc0) return 2;
    if ((b & 0xf0) == 0xe0) return 3;
    if ((b & 0xf8) == 0xf0) return 4;
    return 1;
}

}  // namespace

Gemma3Tokenizer Gemma3Tokenizer::from_spiece_proto(const uint8_t* data, std::size_t len) {
    Gemma3Tokenizer t;
    WireReader r{data, data + len};

    int32_t index = 0;
    while (!r.done()) {
        auto [field, wire] = r.key();
        if (field == 1 && wire == 2) {          // repeated SentencePiece pieces
            auto [pb, pn] = r.bytes();
            WireReader pr{pb, pb + pn};
            std::string piece;
            float score = 0.0f;
            uint32_t type = 1;                  // NORMAL
            while (!pr.done()) {
                auto [pf, pw] = pr.key();
                if (pf == 1 && pw == 2) {
                    auto [sb, sn] = pr.bytes();
                    piece.assign(reinterpret_cast<const char*>(sb), sn);
                } else if (pf == 2 && pw == 5) {
                    score = pr.fixed32();
                } else if (pf == 3 && pw == 0) {
                    type = static_cast<uint32_t>(pr.varint());
                } else {
                    pr.skip(pw);
                }
            }
            // Duplicate pieces would silently shadow; keep the FIRST id, which
            // is the one SentencePiece itself resolves to.
            t.piece_to_id_.emplace(piece, index);
            t.scores_.push_back(score);
            t.types_.push_back(static_cast<uint8_t>(type));
            if (type == 4 && !piece.empty()) {  // USER_DEFINED
                t.user_defined_[static_cast<uint8_t>(piece[0])].push_back(piece);
            }
            ++index;
        } else {
            r.skip(wire);                       // trainer_spec / normalizer_spec
        }
    }

    // Longest-first so match_user_defined can return on the first hit.
    for (auto& [first, list] : t.user_defined_) {
        std::sort(list.begin(), list.end(),
                  [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
    }

    auto b0 = t.piece_to_id_.find("<0x00>");
    if (b0 == t.piece_to_id_.end())
        throw std::runtime_error("gemma3 tokenizer: no byte-fallback pieces in spiece model");
    t.byte0_ = b0->second;

    // The byte range must be contiguous or `byte0_ + b` is wrong.
    auto bff = t.piece_to_id_.find("<0xFF>");
    if (bff == t.piece_to_id_.end() || bff->second != t.byte0_ + 255)
        throw std::runtime_error("gemma3 tokenizer: byte-fallback range is not contiguous");

    spdlog::debug("[gemma3] tokenizer: {} pieces, byte0={}, {} user-defined prefixes",
                  t.scores_.size(), t.byte0_, t.user_defined_.size());
    return t;
}

int32_t Gemma3Tokenizer::piece_id(const std::string& piece) const {
    auto it = piece_to_id_.find(piece);
    return it == piece_to_id_.end() ? kUnk : it->second;
}

std::string Gemma3Tokenizer::match_user_defined(const std::string& s, std::size_t pos) const {
    auto it = user_defined_.find(static_cast<uint8_t>(s[pos]));
    if (it == user_defined_.end()) return {};
    for (const auto& cand : it->second) {   // longest first
        if (cand.size() <= s.size() - pos && std::memcmp(s.data() + pos, cand.data(), cand.size()) == 0)
            return cand;
    }
    return {};
}

void Gemma3Tokenizer::bpe_segment(const std::string& text, std::vector<int64_t>& out) const {
    if (text.empty()) return;

    // Symbols are byte ranges into `text`, linked so a merge is O(1).
    struct Sym { std::size_t begin, end; int prev, next; bool alive; };
    std::vector<Sym> syms;
    syms.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        const std::size_t n = std::min(utf8_len(static_cast<uint8_t>(text[i])), text.size() - i);
        const int idx = static_cast<int>(syms.size());
        syms.push_back({i, i + n, idx - 1, idx + 1, true});
        i += n;
    }
    syms.front().prev = -1;
    syms.back().next  = -1;

    // Highest score wins; ties break to the LEFTMOST pair, matching
    // SentencePiece's own ordering.
    struct Cand {
        float score;
        std::size_t pos;      // begin offset, for the tie-break
        int left, right;
        std::size_t len;      // expected merged length, for staleness detection
        bool operator<(const Cand& o) const {
            if (score != o.score) return score < o.score;
            return pos > o.pos;
        }
    };
    std::priority_queue<Cand> pq;

    auto try_pair = [&](int l, int r) {
        if (l < 0 || r < 0 || !syms[l].alive || !syms[r].alive) return;
        const std::size_t b = syms[l].begin, e = syms[r].end;
        auto it = piece_to_id_.find(text.substr(b, e - b));
        if (it == piece_to_id_.end()) return;
        pq.push({scores_[static_cast<std::size_t>(it->second)], b, l, r, e - b});
    };

    for (std::size_t i = 0; i + 1 < syms.size(); ++i) try_pair(static_cast<int>(i), static_cast<int>(i) + 1);

    while (!pq.empty()) {
        const Cand c = pq.top();
        pq.pop();
        // Stale if either side was consumed by an earlier merge, or if the
        // span they now cover is no longer the one we scored.
        if (!syms[c.left].alive || !syms[c.right].alive) continue;
        if (syms[c.left].next != c.right) continue;
        if (syms[c.right].end - syms[c.left].begin != c.len) continue;

        syms[c.left].end   = syms[c.right].end;
        syms[c.right].alive = false;
        const int nxt = syms[c.right].next;
        syms[c.left].next = nxt;
        if (nxt >= 0) syms[nxt].prev = c.left;

        try_pair(syms[c.left].prev, c.left);
        try_pair(c.left, nxt);
    }

    for (int i = 0; i >= 0; i = syms[static_cast<std::size_t>(i)].next) {
        const auto& s = syms[static_cast<std::size_t>(i)];
        auto it = piece_to_id_.find(text.substr(s.begin, s.end - s.begin));
        if (it != piece_to_id_.end()) {
            out.push_back(it->second);
        } else {
            // Unmergeable single character -> one token per raw byte.
            for (std::size_t b = s.begin; b < s.end; ++b)
                out.push_back(byte0_ + static_cast<uint8_t>(text[b]));
        }
        if (s.next < 0) break;
    }
}

Gemma3Tokenizer::Encoded Gemma3Tokenizer::encode(const std::string& text, bool add_bos,
                                                 int64_t min_length) const {
    std::vector<int64_t> ids;
    if (add_bos) ids.push_back(kBos);

    // Walk the raw text, splitting off USER_DEFINED pieces (which must survive
    // verbatim) and BPE-encoding everything between them.
    std::string pending;
    auto flush = [&] {
        if (pending.empty()) return;
        bpe_segment(pending, ids);
        pending.clear();
    };

    for (std::size_t i = 0; i < text.size();) {
        const std::string ud = match_user_defined(text, i);
        if (!ud.empty()) {
            flush();
            ids.push_back(piece_to_id_.at(ud));
            i += ud.size();
            continue;
        }
        // Whitespace escaping. add_dummy_prefix is off, so this is the ONLY
        // place the marker is introduced — no synthetic leading space.
        if (text[i] == ' ') {
            pending += kSpaceMarker;
            i += 1;
        } else {
            const std::size_t n = std::min(utf8_len(static_cast<uint8_t>(text[i])), text.size() - i);
            pending.append(text, i, n);
            i += n;
        }
    }
    flush();

    // LEFT padding: the real tokens end up as the suffix (see the header note).
    Encoded out;
    const int64_t pad = std::max<int64_t>(0, min_length - static_cast<int64_t>(ids.size()));
    out.ids.assign(static_cast<std::size_t>(pad), kPad);
    out.mask.assign(static_cast<std::size_t>(pad), 0);
    out.ids.insert(out.ids.end(), ids.begin(), ids.end());
    out.mask.insert(out.mask.end(), ids.size(), 1);
    return out;
}

int gemma3_tokenizer_selftest(const std::string& ckpt) {
    auto f = SafetensorsFile::open(ckpt);
    auto e = f->get("spiece_model");
    if (!e) {
        spdlog::error("[gemma3] {} has no `spiece_model` tensor", ckpt);
        return 1;
    }
    auto tok = Gemma3Tokenizer::from_spiece_proto(
        reinterpret_cast<const uint8_t*>(e->data), e->bytes);
    spdlog::info("[gemma3] tokenizer loaded: {} pieces", tok.vocab_size());

    // Oracle from the reference sentencepiece implementation on this exact
    // model file. add_bos is off here so the comparison is against raw
    // sp.encode() output.
    struct Case { const char* text; std::vector<int64_t> want; };
    const std::vector<Case> cases = {
        {"a fox running through a forest, cinematic",
         {236746, 37423, 4710, 1343, 496, 6426, 236764, 60420}},
        {"A red fox leaps over a mossy log; sunlight flickers.",
         {236776, 2604, 37423, 130928, 1024, 496, 47621, 236762, 2212, 236793,
          26808, 42904, 616, 236761}},
        {"\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e test 123",
         {94951, 1594, 236743, 236770, 236778, 236800}},
        {"<start_of_turn>user", {105, 2364}},
        {"  a", {138, 236746}},
    };

    int failures = 0;
    for (const auto& c : cases) {
        auto got = tok.encode(c.text, /*add_bos=*/false, /*min_length=*/0);
        if (got.ids != c.want) {
            spdlog::error("[gemma3] tokenizer MISMATCH for {:?}", c.text);
            std::string g, w;
            for (auto v : got.ids) g += std::to_string(v) + " ";
            for (auto v : c.want)  w += std::to_string(v) + " ";
            spdlog::error("  got  {}", g);
            spdlog::error("  want {}", w);
            ++failures;
        }
    }

    // Padding/BOS behaviour as LTX actually uses it.
    auto p = tok.encode("a fox", /*add_bos=*/true, /*min_length=*/1024);
    if (p.ids.size() != 1024 || p.mask.size() != 1024) {
        spdlog::error("[gemma3] pad length wrong: {}", p.ids.size());
        ++failures;
    } else {
        const int64_t real = 1 + 2;  // bos + "a" + "▁fox"
        for (int64_t i = 0; i < 1024; ++i) {
            const bool want_real = i >= 1024 - real;
            if (p.mask[static_cast<std::size_t>(i)] != (want_real ? 1 : 0) ||
                (!want_real && p.ids[static_cast<std::size_t>(i)] != 0)) {
                spdlog::error("[gemma3] left-padding wrong at {}", i);
                ++failures;
                break;
            }
        }
        if (p.ids[1024 - real] != Gemma3Tokenizer::kBos) {
            spdlog::error("[gemma3] BOS not at the start of the real span");
            ++failures;
        }
    }

    if (failures == 0) spdlog::info("[gemma3] tokenizer selftest PASS ({} cases)", cases.size());
    return failures == 0 ? 0 : 1;
}

}  // namespace foxburrow
