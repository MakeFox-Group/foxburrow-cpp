#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/model_file_unreadable.hpp"   // model_file_version_now and the typed throws of a model file
#include "foxburrow/content_digest.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/unistr.h>

#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace foxburrow {

namespace {
// Hugging Face Qwen2/Qwen3 pre-tokenization, as tokenizer.json declares it: an
// NFC normalizer, then a Split on this regex with "Isolated" behaviour (every
// match, and any unmatched gap, is its own piece). Each piece is then
// byte-level mapped and BPE-merged on its own. \p{L}/\p{N} and the (?!\S)
// lookahead need a Unicode regex engine, hence ICU.
std::vector<std::string> qwen_pretokenize(const std::string& text) {
    static const std::unique_ptr<icu::RegexPattern> pattern = [] {
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<icu::RegexPattern> p(icu::RegexPattern::compile(
            icu::UnicodeString::fromUTF8(
                R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"),
            0, status));
        if (U_FAILURE(status)) throw std::runtime_error(std::string("qwen3 pre-tokenizer regex: ") + u_errorName(status));
        return p;
    }();
    UErrorCode status = U_ZERO_ERROR;
    const auto* nfc = icu::Normalizer2::getNFCInstance(status);
    if (U_FAILURE(status)) throw std::runtime_error(std::string("qwen3 NFC normalizer: ") + u_errorName(status));
    const auto normalized = nfc->normalize(icu::UnicodeString::fromUTF8(text), status);
    if (U_FAILURE(status)) throw std::runtime_error(std::string("qwen3 NFC normalize: ") + u_errorName(status));

    std::unique_ptr<icu::RegexMatcher> matcher(pattern->matcher(normalized, status));
    if (U_FAILURE(status)) throw std::runtime_error(std::string("qwen3 pre-tokenizer matcher: ") + u_errorName(status));
    std::vector<std::string> pieces;
    const auto piece = [&](int32_t begin, int32_t end) {
        std::string utf8;
        normalized.tempSubStringBetween(begin, end).toUTF8String(utf8);
        pieces.push_back(std::move(utf8));
    };
    int32_t last = 0;
    while (matcher->find(status)) {
        const int32_t begin = matcher->start(status), end = matcher->end(status);
        if (U_FAILURE(status)) throw std::runtime_error(std::string("qwen3 pre-tokenizer match: ") + u_errorName(status));
        if (begin > last) piece(last, begin);
        if (end > begin) piece(begin, end);
        last = end;
    }
    if (U_FAILURE(status)) throw std::runtime_error(std::string("qwen3 pre-tokenizer scan: ") + u_errorName(status));
    if (last < normalized.length()) piece(last, normalized.length());
    return pieces;
}
}  // namespace

// Build the GPT-2 / Qwen byte-level byte-encoder mapping. Maps every byte
// 0..255 to a printable Unicode code point. The exact algorithm:
//   - Start with the printable ranges [33..126], [161..172], [174..255].
//   - For all other bytes, assign code points 256, 257, ... in order.
// This ensures every byte has a single-char Unicode representation that
// doesn't collide with the existing printable set.
std::unordered_map<unsigned char, std::uint32_t> Qwen3Tokenizer::byte_encoder() {
    std::unordered_map<unsigned char, std::uint32_t> m;
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<std::uint32_t> cs(bs.begin(), bs.end());
    std::uint32_t n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    for (std::size_t i = 0; i < bs.size(); ++i) {
        m[static_cast<unsigned char>(bs[i])] = cs[i];
    }
    return m;
}

// Encode a Unicode code point as UTF-8 string.
static std::string utf8_encode(std::uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

Qwen3Tokenizer Qwen3Tokenizer::load(const std::filesystem::path& tokenizer_json_path,
                                  std::optional<FileVersion> expected_version) {
    const auto version = expected_version ? expected_version : model_file_version_now(tokenizer_json_path);
    const auto j = nlohmann::json::parse(read_versioned_text(tokenizer_json_path, *version));

    Qwen3Tokenizer t;

    // Byte-encoder map (byte → UTF-8-encoded marker char).
    auto be = byte_encoder();
    for (const auto& [b, cp] : be) {
        auto marker = utf8_encode(cp);
        t.byte_to_unicode_[b] = marker;
        t.unicode_to_byte_[marker] = b;   // inverse, for decode()
    }

    // Vocab from `model.vocab`.
    if (!j.contains("model") || !j["model"].contains("vocab")) {
        throw std::runtime_error("tokenizer.json: missing model.vocab");
    }
    for (const auto& [tok, id] : j["model"]["vocab"].items()) {
        auto tid = id.get<std::int64_t>();
        t.token_to_id_[tok] = tid;
        t.id_to_token_[tid] = tok;    // reverse, for decode()
    }

    // Merges from `model.merges` (each entry "a b" or ["a","b"]).
    if (j["model"].contains("merges")) {
        std::int32_t rank = 0;
        for (const auto& m : j["model"]["merges"]) {
            std::string key;
            if (m.is_string()) {
                key = m.get<std::string>();
            } else if (m.is_array() && m.size() == 2) {
                key = m[0].get<std::string>() + " " + m[1].get<std::string>();
            } else {
                continue;
            }
            t.merge_ranks_[key] = rank++;
        }
    }

    // Special tokens from `added_tokens` (longer first for prefix matching).
    if (j.contains("added_tokens")) {
        for (const auto& at : j["added_tokens"]) {
            if (!at.contains("content") || !at.contains("id")) continue;
            t.special_tokens_.emplace_back(at["content"].get<std::string>(),
                                           at["id"].get<std::int64_t>());
        }
    }
    std::sort(t.special_tokens_.begin(), t.special_tokens_.end(),
              [](const auto& a, const auto& b) {
                  return a.first.size() > b.first.size();
              });
    for (const auto& [content, id] : t.special_tokens_)
        t.id_to_special_[id] = content;   // for decode()'s special handling

    // Defaults already set in struct; could override from tokenizer_config.json.
    return t;
}

// Run BPE on a UTF-8 string (already byte-encoded into marker UTF-8). Returns
// the list of sub-tokens that the model knows.
std::vector<std::string> Qwen3Tokenizer::bpe(const std::string& token) const {
    // Split into per-code-point pieces.
    std::vector<std::string> word;
    for (std::size_t i = 0; i < token.size(); ) {
        unsigned char c = static_cast<unsigned char>(token[i]);
        std::size_t cp_len = (c < 0x80) ? 1 :
                             (c < 0xE0) ? 2 :
                             (c < 0xF0) ? 3 : 4;
        if (i + cp_len > token.size()) cp_len = token.size() - i;
        word.emplace_back(token.substr(i, cp_len));
        i += cp_len;
    }
    if (word.size() < 2) return word;

    while (true) {
        std::int32_t best_rank = std::numeric_limits<std::int32_t>::max();
        std::size_t best_i = static_cast<std::size_t>(-1);
        std::string best_key;
        for (std::size_t i = 0; i + 1 < word.size(); ++i) {
            std::string key = word[i] + " " + word[i + 1];
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
                best_key = std::move(key);
            }
        }
        if (best_i == static_cast<std::size_t>(-1)) break;
        // Merge positions best_i and best_i+1.
        std::vector<std::string> next;
        next.reserve(word.size() - 1);
        for (std::size_t i = 0; i < word.size(); ++i) {
            if (i == best_i) {
                next.push_back(word[i] + word[i + 1]);
                ++i;
            } else {
                next.push_back(std::move(word[i]));
            }
        }
        word = std::move(next);
    }
    return word;
}

std::vector<std::int64_t> Qwen3Tokenizer::encode(const std::string& text) const {
    std::vector<std::int64_t> ids;
    ids.reserve(text.size());

    // Special tokens are split out verbatim first, as Hugging Face does for
    // added tokens; the text between them is normalized, pre-tokenized and
    // BPE-encoded piece by piece.
    const auto encode_text = [&](const std::string& segment) {
        if (segment.empty()) return;
        for (const auto& word : qwen_pretokenize(segment)) {
            std::string mapped;
            for (unsigned char c : word) {
                auto it = byte_to_unicode_.find(c);
                if (it != byte_to_unicode_.end()) mapped += it->second;
            }
            for (auto& p : bpe(mapped)) {
                auto it = token_to_id_.find(p);
                if (it != token_to_id_.end()) ids.push_back(it->second);
                else spdlog::warn("qwen3 tokenizer: unknown subword '{}' (skipped)", p);
            }
        }
    };
    std::size_t i = 0, segment_start = 0;
    while (i < text.size()) {
        bool matched_special = false;
        for (const auto& [stok, sid] : special_tokens_) {
            if (text.compare(i, stok.size(), stok) == 0) {
                encode_text(text.substr(segment_start, i - segment_start));
                ids.push_back(sid);
                i += stok.size();
                segment_start = i;
                matched_special = true;
                break;
            }
        }
        if (!matched_special) ++i;
    }
    encode_text(text.substr(segment_start));
    return ids;
}

std::string Qwen3Tokenizer::decode(const std::vector<int64_t>& ids,
                                   bool skip_special) const {
    std::string out;
    std::string byte_buf;   // accumulated byte-level marker codepoints
    // Map the marker codepoints in byte_buf back to raw bytes and append to out.
    auto flush = [&]() {
        for (std::size_t i = 0; i < byte_buf.size(); ) {
            unsigned char c = static_cast<unsigned char>(byte_buf[i]);
            std::size_t cp_len = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
            if (i + cp_len > byte_buf.size()) cp_len = byte_buf.size() - i;
            auto marker = byte_buf.substr(i, cp_len);
            auto it = unicode_to_byte_.find(marker);
            if (it != unicode_to_byte_.end())
                out.push_back(static_cast<char>(it->second));
            i += cp_len;
        }
        byte_buf.clear();
    };
    for (auto id : ids) {
        auto sp = id_to_special_.find(id);
        if (sp != id_to_special_.end()) {          // special/added token
            flush();
            if (!skip_special) out += sp->second;
            continue;
        }
        auto it = id_to_token_.find(id);
        if (it != id_to_token_.end()) byte_buf += it->second;
    }
    flush();
    return out;
}

std::vector<std::int64_t> Qwen3Tokenizer::encode_with_bos(const std::string& text) const {
    auto ids = encode(text);
    ids.insert(ids.begin(), bos_id);
    return ids;
}

std::string Qwen3Tokenizer::apply_chat_template(const std::string& user_message,
                                                bool enable_thinking) const
{
    // CRITICAL: the Qwen3 chat template adds `<think>\n\n</think>\n\n` only
    // when enable_thinking == FALSE (it's the "skip thinking" sentinel).
    // With enable_thinking == TRUE (what Z-Image uses), the prompt ends
    // immediately after `<|im_start|>assistant\n` — no extra suffix.
    std::string out;
    out.reserve(user_message.size() + 80);
    out += "<|im_start|>user\n";
    out += user_message;
    out += "<|im_end|>\n<|im_start|>assistant\n";
    if (!enable_thinking) {
        out += "<think>\n\n</think>\n\n";
    }
    return out;
}

}  // namespace foxburrow
