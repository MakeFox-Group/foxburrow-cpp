#include "foxburrow/llama3_tokenizer.hpp"
#include "foxburrow/content_digest.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace foxburrow {

// ---------------------------------------------------------------------------
// Byte ↔ Unicode marker table (GPT-2 / Llama 3 byte-level encoding).
// ---------------------------------------------------------------------------

std::unordered_map<unsigned char, std::uint32_t>
Llama3Tokenizer::byte_encoder_map()
{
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

static std::string utf8_encode_cp(std::uint32_t cp) {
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

// ---------------------------------------------------------------------------
// Loading.
// ---------------------------------------------------------------------------

Llama3Tokenizer Llama3Tokenizer::load(
    const std::filesystem::path& tokenizer_json_path,
    std::optional<FileVersion> expected_version)
{
    const auto version = expected_version ? expected_version : FileVersion::read(tokenizer_json_path);
    if (!version) {
        throw std::runtime_error("Llama3Tokenizer: can't open " + tokenizer_json_path.string());
    }
    const auto j = nlohmann::json::parse(read_versioned_text(tokenizer_json_path, *version));

    Llama3Tokenizer t;

    // Build the byte ↔ marker tables.
    auto be = byte_encoder_map();
    for (const auto& [b, cp] : be) {
        auto s = utf8_encode_cp(cp);
        t.byte_to_unicode_[b] = s;
        t.unicode_to_byte_[s] = b;
    }

    // Vocab.
    if (!j.contains("model") || !j["model"].contains("vocab")) {
        throw std::runtime_error("Llama3Tokenizer: tokenizer.json missing model.vocab");
    }
    for (const auto& [tok, id] : j["model"]["vocab"].items()) {
        const auto i = id.get<std::int64_t>();
        t.token_to_id_[tok] = i;
        t.id_to_token_[i]   = tok;
    }

    // Merges.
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

    // Added tokens.
    if (j.contains("added_tokens")) {
        for (const auto& at : j["added_tokens"]) {
            if (!at.contains("content") || !at.contains("id")) continue;
            const auto content = at["content"].get<std::string>();
            const auto id = at["id"].get<std::int64_t>();
            t.special_tokens_.emplace_back(content, id);
            t.token_to_id_[content] = id;
            t.id_to_token_[id]      = content;
            t.is_special_id_[id]    = true;
        }
    }
    // Longest-first for greedy matching.
    std::sort(t.special_tokens_.begin(), t.special_tokens_.end(),
              [](const auto& a, const auto& b) {
                  return a.first.size() > b.first.size();
              });

    return t;
}

// ---------------------------------------------------------------------------
// Pre-tokenizer (Llama 3 regex semantics, hand-rolled).
// ---------------------------------------------------------------------------

namespace {

inline bool is_ascii_letter(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
inline bool is_ascii_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}
inline bool is_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
           c == 0x0B || c == 0x0C;
}
inline bool is_newline(unsigned char c) {
    return c == '\n' || c == '\r';
}
// For our purposes \p{L} = ASCII letter OR UTF-8 multibyte (0x80+).
inline bool is_letter(unsigned char c) {
    return is_ascii_letter(c) || c >= 0x80;
}
inline bool is_digit(unsigned char c) { return is_ascii_digit(c); }
inline bool is_letter_or_digit(unsigned char c) { return is_letter(c) || is_digit(c); }

// Case-insensitive ASCII equal.
inline bool ieq_ascii(char a, char b) {
    if (a >= 'A' && a <= 'Z') a += ('a' - 'A');
    if (b >= 'A' && b <= 'Z') b += ('a' - 'A');
    return a == b;
}

// Does text[i..i+len) match `needle` case-insensitively (ASCII)?
inline bool match_ci(const std::string& text, std::size_t i, const std::string& needle) {
    if (i + needle.size() > text.size()) return false;
    for (std::size_t k = 0; k < needle.size(); ++k) {
        if (!ieq_ascii(text[i + k], needle[k])) return false;
    }
    return true;
}

}  // namespace

std::vector<std::string> Llama3Tokenizer::pretokenize_(const std::string& text) const {
    static const std::vector<std::string> contractions = {
        "'s", "'t", "'re", "'ve", "'m", "'ll", "'d"
    };

    std::vector<std::string> out;
    out.reserve(text.size() / 4 + 1);

    const std::size_t n = text.size();
    std::size_t i = 0;

    while (i < n) {
        // 1. Contractions (case-insensitive).
        bool matched = false;
        for (const auto& c : contractions) {
            if (match_ci(text, i, c)) {
                out.push_back(text.substr(i, c.size()));
                i += c.size();
                matched = true;
                break;
            }
        }
        if (matched) continue;

        const unsigned char ch = static_cast<unsigned char>(text[i]);

        // 2. [^\r\n L D]? L+   — optional non-letter/non-digit + letters.
        // We try this if either: (a) ch is a letter, or (b) ch is a
        // non-letter non-digit non-newline AND the next char is a letter.
        if (is_letter(ch)) {
            std::size_t j = i;
            while (j < n && is_letter(static_cast<unsigned char>(text[j]))) ++j;
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (!is_letter_or_digit(ch) && !is_newline(ch) && i + 1 < n &&
            is_letter(static_cast<unsigned char>(text[i + 1])))
        {
            std::size_t j = i + 1;
            while (j < n && is_letter(static_cast<unsigned char>(text[j]))) ++j;
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // 3. \p{N}{1,3}  — 1-3 digits.
        if (is_digit(ch)) {
            std::size_t j = i + 1;
            while (j < n && j - i < 3 && is_digit(static_cast<unsigned char>(text[j]))) {
                ++j;
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // 4. " ?[^\s L D]+[\r\n]*"  — optional leading space + symbols/punct + trailing newlines.
        // Try this if either (a) we're on a non-letter-non-digit-non-ws char,
        // or (b) we're on a space and the next char is a punct char.
        bool try_punct = false;
        std::size_t start = i;
        if (!is_ws(ch) && !is_letter_or_digit(ch)) {
            try_punct = true;
        } else if (ch == ' ' && i + 1 < n) {
            unsigned char nxt = static_cast<unsigned char>(text[i + 1]);
            if (!is_ws(nxt) && !is_letter_or_digit(nxt)) {
                try_punct = true;
                start = i;  // include the leading space
            }
        }
        if (try_punct) {
            std::size_t j = (ch == ' ') ? i + 1 : i;
            while (j < n) {
                unsigned char c = static_cast<unsigned char>(text[j]);
                if (is_ws(c) || is_letter_or_digit(c)) break;
                ++j;
            }
            // Eat trailing newlines.
            while (j < n && is_newline(static_cast<unsigned char>(text[j]))) ++j;
            if (j > start) {
                out.push_back(text.substr(start, j - start));
                i = j;
                continue;
            }
        }

        // 5. \s*[\r\n]+  — whitespace including required newline.
        // 6. \s+(?!\S)   — trailing whitespace.
        // 7. \s+         — any whitespace.
        if (is_ws(ch)) {
            // Collect a run of whitespace.
            std::size_t j = i;
            bool has_newline = false;
            while (j < n && is_ws(static_cast<unsigned char>(text[j]))) {
                if (is_newline(static_cast<unsigned char>(text[j]))) has_newline = true;
                ++j;
            }
            if (has_newline) {
                // \s*[\r\n]+ ate the whole run including trailing whitespace.
                // Actually the regex is \s*[\r\n]+ which is "non-newline-ws*
                // then newline+" — so it stops at the LAST newline; trailing
                // spaces after the newline go to a separate token.
                // Find the position right after the last newline.
                std::size_t last_nl = j;
                while (last_nl > i &&
                       !is_newline(static_cast<unsigned char>(text[last_nl - 1])))
                {
                    --last_nl;
                }
                // [i .. last_nl) = \s* + \n+
                if (last_nl > i) {
                    out.push_back(text.substr(i, last_nl - i));
                    i = last_nl;
                }
                if (i < j) {
                    // Trailing whitespace after the newline goes to a single
                    // token (matches \s+ / \s+(?!\S)).
                    out.push_back(text.substr(i, j - i));
                    i = j;
                }
                continue;
            }
            // No newlines in this run. Apply \s+(?!\S) vs \s+:
            //   If the run is at end of input, it matches \s+(?!\S).
            //   Otherwise it matches \s+ (or \s+(?!\S) wraps the run except
            //   the final char which precedes a non-whitespace — but the
            //   regex engine would still produce a single token).
            // Either way, emit as one token.
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // Should not reach here for valid UTF-8 text; safety fallback.
        out.push_back(text.substr(i, 1));
        ++i;
    }
    return out;
}

// ---------------------------------------------------------------------------
// BPE.
// ---------------------------------------------------------------------------

std::vector<std::string> Llama3Tokenizer::bpe_(const std::string& token) const {
    std::vector<std::string> word;
    word.reserve(token.size());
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
        for (std::size_t i = 0; i + 1 < word.size(); ++i) {
            std::string key = word[i] + " " + word[i + 1];
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
            }
        }
        if (best_i == static_cast<std::size_t>(-1)) break;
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

void Llama3Tokenizer::encode_chunk_(const std::string& chunk,
                                    std::vector<std::int64_t>& out) const
{
    // Byte-encode the chunk into the marker UTF-8 alphabet.
    std::string mapped;
    mapped.reserve(chunk.size() * 2);
    for (unsigned char c : chunk) {
        auto it = byte_to_unicode_.find(c);
        if (it != byte_to_unicode_.end()) mapped += it->second;
    }
    auto pieces = bpe_(mapped);
    for (auto& p : pieces) {
        auto it = token_to_id_.find(p);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        } else {
            spdlog::warn("Llama3 tokenizer: unknown subword '{}' (skipped)", p);
        }
    }
}

// ---------------------------------------------------------------------------
// Public encoding API.
// ---------------------------------------------------------------------------

std::vector<std::int64_t> Llama3Tokenizer::encode(const std::string& text) const {
    std::vector<std::int64_t> ids;
    ids.reserve(text.size());

    const std::size_t n = text.size();
    std::size_t i = 0;
    std::string pending;  // text between special tokens

    auto flush_pending = [&]() {
        if (pending.empty()) return;
        auto chunks = pretokenize_(pending);
        for (auto& c : chunks) encode_chunk_(c, ids);
        pending.clear();
    };

    while (i < n) {
        bool matched = false;
        for (const auto& [stok, sid] : special_tokens_) {
            if (text.compare(i, stok.size(), stok) == 0) {
                flush_pending();
                ids.push_back(sid);
                i += stok.size();
                matched = true;
                break;
            }
        }
        if (!matched) {
            pending.push_back(text[i]);
            ++i;
        }
    }
    flush_pending();
    return ids;
}

std::vector<std::int64_t> Llama3Tokenizer::apply_joycaption_template(
    const std::string& system_message,
    const std::string& user_message,
    const std::string& date_string) const
{
    // From chat_template.json — JoyCaption uses Llama 3.1's chat format
    // with three image marker tokens injected between the user-header and
    // the user content.
    std::string s;
    s.reserve(system_message.size() + user_message.size() + 256);

    s += "<|begin_of_text|>";
    s += "<|start_header_id|>system<|end_header_id|>\n\n";
    s += "Cutting Knowledge Date: December 2023\n";
    s += "Today Date: " + date_string + "\n\n";
    s += system_message;
    s += "<|eot_id|>";
    s += "<|start_header_id|>user<|end_header_id|>\n\n";
    s += "<|reserved_special_token_70|><|reserved_special_token_69|><|reserved_special_token_71|>";
    s += user_message;
    s += "<|eot_id|>";
    s += "<|start_header_id|>assistant<|end_header_id|>\n\n";

    return encode(s);
}

// ---------------------------------------------------------------------------
// Decoding (for generation output).
// ---------------------------------------------------------------------------

std::string Llama3Tokenizer::decode_one(std::int64_t id) const {
    auto it = id_to_token_.find(id);
    if (it == id_to_token_.end()) return "";
    return it->second;
}

std::string Llama3Tokenizer::decode(const std::vector<std::int64_t>& ids,
                                    bool skip_specials) const
{
    // Concatenate raw marker strings, then convert markers back to bytes.
    std::string marker_concat;
    for (auto id : ids) {
        if (skip_specials && is_special_id_.count(id)) continue;
        auto it = id_to_token_.find(id);
        if (it != id_to_token_.end()) marker_concat += it->second;
    }
    // marker_concat is UTF-8 of marker code points. Walk code points and
    // map each back to a byte; the byte stream is the original UTF-8 text.
    std::string out;
    out.reserve(marker_concat.size());
    std::size_t i = 0;
    while (i < marker_concat.size()) {
        unsigned char c = static_cast<unsigned char>(marker_concat[i]);
        std::size_t cp_len = (c < 0x80) ? 1 :
                             (c < 0xE0) ? 2 :
                             (c < 0xF0) ? 3 : 4;
        if (i + cp_len > marker_concat.size()) cp_len = marker_concat.size() - i;
        auto marker = marker_concat.substr(i, cp_len);
        auto it = unicode_to_byte_.find(marker);
        if (it != unicode_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            // Unknown marker — just emit raw bytes.
            out += marker;
        }
        i += cp_len;
    }
    return out;
}

}  // namespace foxburrow
