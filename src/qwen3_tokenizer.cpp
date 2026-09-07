#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/content_digest.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace foxburrow {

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
    const auto version = expected_version ? expected_version : FileVersion::read(tokenizer_json_path);
    if (!version) throw std::runtime_error("can't open tokenizer.json: " + tokenizer_json_path.string());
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

    std::size_t i = 0;
    while (i < text.size()) {
        // Try matching a special token at this position first.
        bool matched_special = false;
        for (const auto& [stok, sid] : special_tokens_) {
            if (text.compare(i, stok.size(), stok) == 0) {
                ids.push_back(sid);
                i += stok.size();
                matched_special = true;
                break;
            }
        }
        if (matched_special) continue;

        // Pre-tokenize a "word" up to the next whitespace or special token.
        // Qwen3/GPT-style pre-tokenizer is more complex (regex-based), but for
        // our use case the simple split-on-whitespace + leading-space marker
        // works for prompts. Each chunk gets BPE-encoded individually.
        std::size_t word_start = i;
        while (i < text.size() && text[i] != ' ' && text[i] != '\n' && text[i] != '\t') {
            ++i;
        }
        // Include one leading space if present (GPT-style "▁" marker is the
        // byte-level encoded space, which becomes "Ġ" in the byte_to_unicode
        // table — character 0x120 in our marker space).
        std::size_t word_end = i;
        if (word_end == word_start && i < text.size()) {
            // i was already at whitespace. Do NOT emit the space as a standalone
            // pre-token: in the reference Qwen3/GPT-2 byte-level BPE pre-tokenizer
            // an inter-word space is encoded EXACTLY ONCE, as the leading "Ġ"
            // marker of the FOLLOWING word (handled below at the leading-space
            // attach). Emitting it here too would double-encode every inter-word
            // space, producing wrong token ids for multi-word prompts. Just skip
            // past the whitespace; the next word picks it up as its "Ġ" prefix.
            ++i;
            continue;
        }

        std::string word = text.substr(word_start, word_end - word_start);
        // If the previous emitted text had a trailing space, attach it as the
        // leading marker for this word — GPT-2/Qwen convention.
        if (word_start > 0 && (text[word_start - 1] == ' ')) {
            word = " " + word;
        }

        // Byte-encode the word.
        std::string mapped;
        for (unsigned char c : word) {
            auto it = byte_to_unicode_.find(c);
            if (it != byte_to_unicode_.end()) mapped += it->second;
        }

        auto pieces = bpe(mapped);
        for (auto& p : pieces) {
            auto it = token_to_id_.find(p);
            if (it != token_to_id_.end()) {
                ids.push_back(it->second);
            } else {
                spdlog::warn("qwen3 tokenizer: unknown subword '{}' (skipped)", p);
            }
        }
    }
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
