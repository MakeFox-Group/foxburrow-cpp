#include "foxburrow/t5_tokenizer.hpp"
#include "foxburrow/model_file_unreadable.hpp"   // model_file_version_now and the typed throws of a model file

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace foxburrow {

namespace {

// Byte length of the UTF-8 code point whose lead byte is `c`.
inline std::size_t utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 0x6) return 2;   // 110xxxxx
    if ((c >> 4) == 0xE) return 3;   // 1110xxxx
    if ((c >> 3) == 0x1E) return 4;  // 11110xxx
    return 1;                        // invalid lead byte -> consume one byte
}

// Split a UTF-8 string into per-code-point substrings (advances by whole code
// points, which is what the <unk> fallback needs).
std::vector<std::string> utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) {
        std::size_t len = utf8_len(static_cast<unsigned char>(s[i]));
        if (i + len > s.size()) len = 1;  // truncated tail — emit one byte
        out.emplace_back(s, i, len);
        i += len;
    }
    return out;
}

int utf8_count(const std::string& s) {
    int n = 0;
    for (std::size_t i = 0; i < s.size();) {
        i += utf8_len(static_cast<unsigned char>(s[i]));
        ++n;
    }
    return n;
}

inline bool is_ascii_ws(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' ||
           ch == '\v';
}

}  // namespace

// The Metaspace replacement character U+2581 ("▁"), as UTF-8 bytes.
static const std::string kMeta = "\xE2\x96\x81";

// SentencePiece's nmt_nfkc, the rule set T5's Precompiled charsmap encodes:
// NFKC, every whitespace code point (including tab, newline and the Unicode
// space separators) folded to U+0020, and other control and format characters
// (zero-width space, BOM, ...) removed.
std::string T5Tokenizer::nmt_nfkc(const std::string& text) {
    UErrorCode status = U_ZERO_ERROR;
    const auto* nfkc = icu::Normalizer2::getNFKCInstance(status);
    if (U_FAILURE(status)) throw std::runtime_error(std::string("t5 NFKC normalizer: ") + u_errorName(status));
    const auto folded = nfkc->normalize(icu::UnicodeString::fromUTF8(text), status);
    if (U_FAILURE(status)) throw std::runtime_error(std::string("t5 NFKC normalize: ") + u_errorName(status));
    icu::UnicodeString cleaned;
    for (int32_t i = 0; i < folded.length();) {
        const UChar32 cp = folded.char32At(i);
        i += U16_LENGTH(cp);
        const auto type = u_charType(cp);
        if (u_isUWhiteSpace(cp)) cleaned.append(static_cast<UChar32>(0x20));
        else if (type != U_CONTROL_CHAR && type != U_FORMAT_CHAR) cleaned.append(cp);
    }
    std::string out;
    cleaned.toUTF8String(out);
    return out;
}

std::string T5Tokenizer::normalize_and_metaspace(const std::string& raw) {
    // The shipped normalizer is
    //   Sequence[ Precompiled(charsmap), Strip(right), Replace(/ {2,}/ -> "▁") ]
    // followed by the Metaspace pre-tokenizer (add_prefix_space,
    // prepend_scheme="first"). Precompiled is nmt_nfkc above. The other three
    // fold into one pass: every maximal whitespace run collapses to a single
    // "▁", trailing whitespace is dropped, and one leading "▁" is guaranteed —
    // except for text that is empty after stripping, which stays empty.
    const std::string text = nmt_nfkc(raw);
    std::string out;
    out.reserve(text.size() + kMeta.size());
    bool pending_ws = false;
    for (char ch : text) {
        if (is_ascii_ws(ch)) {
            pending_ws = true;
            continue;
        }
        // A whitespace run that is not leading (out non-empty) and not trailing
        // (we found a following non-ws char) becomes a single "▁". A leading run
        // is left for the prepend below; a trailing run is dropped entirely.
        if (pending_ws && !out.empty()) out += kMeta;
        out.push_back(ch);
        pending_ws = false;
    }
    if (out.empty()) return out;
    // Metaspace prepend (add_prefix_space, prepend_scheme="first"): ensure the
    // string begins with exactly one "▁".
    if (out.compare(0, kMeta.size(), kMeta) != 0) out = kMeta + out;
    return out;
}

T5Tokenizer T5Tokenizer::load(const std::filesystem::path& tokenizer_json_path) {
    std::ifstream f(tokenizer_json_path);
    if (!f) throw_model_file_error(errno ? errno : ENOENT, tokenizer_json_path, "open");

    nlohmann::json j;
    f >> j;

    T5Tokenizer t;

    if (!j.contains("model") || !j["model"].contains("vocab"))
        throw std::runtime_error("t5 tokenizer.json: missing model.vocab");
    const auto& model = j["model"];
    if (model.value("type", std::string{}) != "Unigram")
        spdlog::warn("[t5-tok] model.type != Unigram ('{}'); parsing as Unigram anyway",
                     model.value("type", std::string{}));
    if (model.value("byte_fallback", false))
        spdlog::warn("[t5-tok] model.byte_fallback is true but this encoder uses "
                     "<unk>; byte-fallback pieces are not emitted");

    if (model.contains("unk_id") && model["unk_id"].is_number())
        t.unk_id_ = model["unk_id"].get<int>();

    // Control / special ids to EXCLUDE from the lattice: a literal "</s>" in the
    // text must not tokenize to id 1, and the <extra_id_*> sentinels must not be
    // produced by segmenting ordinary text. These are exactly the added_tokens:
    // <pad>=0, </s>=1, <unk>=2, <extra_id_0..99>=32000..32099. This mirrors
    // SentencePiece, which keeps CONTROL/UNKNOWN pieces out of the match trie.
    std::unordered_set<std::int64_t> special;
    if (j.contains("added_tokens")) {
        for (const auto& at : j["added_tokens"]) {
            if (at.contains("id")) special.insert(at["id"].get<std::int64_t>());
        }
    }
    special.insert(t.unk_id_);  // unk is the fallback, never a lattice match

    const auto& vocab = model["vocab"];
    t.vocab_size_ = vocab.size();
    float min_score = std::numeric_limits<float>::infinity();
    int max_chars = 1;
    std::int64_t id = 0;
    for (const auto& entry : vocab) {
        // entry = [piece, log_score]
        std::string piece = entry[0].get<std::string>();
        const float score = entry[1].get<float>();
        if (!special.count(id)) {
            const int cc = utf8_count(piece);
            if (score < min_score) min_score = score;
            if (cc > max_chars) max_chars = cc;
            t.pieces_.emplace(std::move(piece), Piece{id, score});
        }
        ++id;
    }
    if (!std::isfinite(min_score)) min_score = 0.0f;  // degenerate (no normal pieces)
    // SentencePiece unk score = min piece score minus the fixed kUnkPenalty (10).
    // Strictly below every real piece, so <unk> is only ever taken when nothing
    // else covers a code point.
    t.unk_score_ = min_score - 10.0f;
    t.max_piece_chars_ = max_chars;

    spdlog::info("[t5-tok] loaded {} pieces (vocab {}, max {} chars, unk_score {:.3f})",
                 t.pieces_.size(), t.vocab_size_, t.max_piece_chars_, t.unk_score_);
    return t;
}

std::vector<std::int64_t> T5Tokenizer::encode(const std::string& text) const {
    const std::string s = normalize_and_metaspace(text);
    const std::vector<std::string> chars = utf8_chars(s);
    const std::size_t n = chars.size();

    constexpr float kNeg = -std::numeric_limits<float>::infinity();
    // best[i] = best cumulative score reaching code-point boundary i.
    std::vector<float> best(n + 1, kNeg);
    // back[i] = (previous boundary, id chosen for the segment [prev, i)).
    std::vector<std::pair<int, std::int64_t>> back(n + 1, {-1, -1});
    best[0] = 0.0f;

    for (std::size_t i = 0; i < n; ++i) {
        if (best[i] == kNeg) continue;

        // Relax every known piece that starts at i (bounded by the longest piece).
        bool has_single_char = false;
        std::string cur;
        const std::size_t max_j =
            std::min(n, i + static_cast<std::size_t>(max_piece_chars_));
        for (std::size_t k = i; k < max_j; ++k) {
            cur += chars[k];
            const auto it = pieces_.find(cur);
            if (it == pieces_.end()) continue;
            if (k == i) has_single_char = true;  // a 1-code-point piece exists here
            const std::size_t jj = k + 1;
            const float sc = best[i] + it->second.score;
            if (sc > best[jj]) {
                best[jj] = sc;
                back[jj] = {static_cast<int>(i), it->second.id};
            }
        }

        // <unk> fallback covering exactly one code point. SentencePiece only adds
        // it when no single-code-point piece matches here; since unk_score is
        // strictly below every piece score this is equivalent to always adding it,
        // but we mirror the reference for clarity.
        if (!has_single_char) {
            const std::size_t jj = i + 1;
            const float sc = best[i] + unk_score_;
            if (sc > best[jj]) {
                best[jj] = sc;
                back[jj] = {static_cast<int>(i), unk_id_};
            }
        }
    }

    // Backtrack. The unk fallback guarantees every boundary is reachable, so this
    // always walks cleanly back to 0 for a non-empty string.
    std::vector<std::int64_t> ids;
    int i = static_cast<int>(n);
    while (i > 0) {
        const auto [prev, id] = back[i];
        if (prev < 0) break;  // unreachable in practice
        ids.push_back(id);
        i = prev;
    }
    std::reverse(ids.begin(), ids.end());
    // Hugging Face's Unigram model fuses a run of unknown code points into a
    // single <unk> (fuse_unk, on by default).
    ids.erase(std::unique(ids.begin(), ids.end(),
                          [&](std::int64_t a, std::int64_t b) { return a == unk_id_ && b == unk_id_; }),
              ids.end());

    if (add_eos) ids.push_back(eos_id());  // trailing </s>
    return ids;
}

}  // namespace foxburrow
