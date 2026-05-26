#include "foxburrow/tokenization.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace foxburrow {

namespace {

// Encode a single Unicode code point as UTF-8.
std::string utf8_encode(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

// CLIP's bytes-to-unicode: each byte 0..255 -> a unique printable Unicode char,
// encoded as UTF-8. Reference: openai/CLIP simple_tokenizer.py.
std::unordered_map<uint8_t, std::string> build_byte_to_unicode() {
    std::vector<uint32_t> bs;
    for (uint32_t c = '!';     c <= '~';     ++c) bs.push_back(c);
    for (uint32_t c = 0xA1;    c <= 0xAC;    ++c) bs.push_back(c);
    for (uint32_t c = 0xAE;    c <= 0xFF;    ++c) bs.push_back(c);
    std::vector<uint32_t> cs = bs;
    uint32_t n = 0;
    for (uint32_t b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    std::unordered_map<uint8_t, std::string> out;
    for (std::size_t i = 0; i < bs.size(); ++i) {
        out[static_cast<uint8_t>(bs[i])] = utf8_encode(cs[i]);
    }
    return out;
}

// ASCII helpers (CLIP lowercases all input).
bool is_ascii_letter(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_ascii_digit(unsigned char c) { return c >= '0' && c <= '9'; }
bool is_ascii_whitespace(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

// Decode one UTF-8 codepoint starting at idx. Sets `consumed` to bytes used.
// Returns the codepoint, or replacement char on invalid sequences.
[[maybe_unused]] uint32_t utf8_decode(std::string_view s, std::size_t idx, std::size_t& consumed) {
    if (idx >= s.size()) { consumed = 0; return 0; }
    auto b0 = static_cast<unsigned char>(s[idx]);
    if (b0 < 0x80) { consumed = 1; return b0; }
    if ((b0 & 0xE0) == 0xC0 && idx + 1 < s.size()) {
        consumed = 2;
        return ((b0 & 0x1F) << 6) | (static_cast<unsigned char>(s[idx + 1]) & 0x3F);
    }
    if ((b0 & 0xF0) == 0xE0 && idx + 2 < s.size()) {
        consumed = 3;
        return ((b0 & 0x0F) << 12)
             | ((static_cast<unsigned char>(s[idx + 1]) & 0x3F) << 6)
             | (static_cast<unsigned char>(s[idx + 2]) & 0x3F);
    }
    if ((b0 & 0xF8) == 0xF0 && idx + 3 < s.size()) {
        consumed = 4;
        return ((b0 & 0x07) << 18)
             | ((static_cast<unsigned char>(s[idx + 1]) & 0x3F) << 12)
             | ((static_cast<unsigned char>(s[idx + 2]) & 0x3F) << 6)
             | (static_cast<unsigned char>(s[idx + 3]) & 0x3F);
    }
    consumed = 1;
    return 0xFFFD;
}

// Lowercase ASCII letters; pass others through.
std::string ascii_lower(std::string_view s) {
    std::string r;
    r.reserve(s.size());
    for (char c : s) {
        r.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return r;
}

}  // anonymous namespace

const std::unordered_map<uint8_t, std::string>& ClipBPE::byte_to_unicode() {
    static const auto map = build_byte_to_unicode();
    return map;
}

std::vector<std::string> ClipBPE::pretokenize(std::string_view text) {
    // CLIP's regex (approximate, English-focused):
    //   contractions  's 't 're 've 'm 'll 'd   (case-insensitive after lowercase)
    //   letter runs   [a-z\x80-\xff]+
    //   single digit  [0-9]
    //   other runs    [^\sa-z\x80-\xff0-9]+
    // Whitespace is splitter, not emitted (but joined with leading space on the
    // following token via the trick in encode()).
    std::vector<std::string> pre;
    const std::string lowered = ascii_lower(text);
    std::size_t i = 0;
    while (i < lowered.size()) {
        unsigned char c = static_cast<unsigned char>(lowered[i]);

        if (is_ascii_whitespace(c)) { ++i; continue; }

        // Contractions: 's, 't, 're, 've, 'm, 'll, 'd
        if (c == '\'' && i + 1 < lowered.size()) {
            auto starts = [&](const char* s) {
                std::size_t n = std::strlen(s);
                return lowered.compare(i, n, s) == 0;
            };
            if (starts("'re")) { pre.emplace_back("'re"); i += 3; continue; }
            if (starts("'ve")) { pre.emplace_back("'ve"); i += 3; continue; }
            if (starts("'ll")) { pre.emplace_back("'ll"); i += 3; continue; }
            if (starts("'s"))  { pre.emplace_back("'s");  i += 2; continue; }
            if (starts("'t"))  { pre.emplace_back("'t");  i += 2; continue; }
            if (starts("'m"))  { pre.emplace_back("'m");  i += 2; continue; }
            if (starts("'d"))  { pre.emplace_back("'d");  i += 2; continue; }
        }

        // Letter run: ASCII letters or any non-ASCII byte (treat high bytes as letters).
        if (is_ascii_letter(c) || c >= 0x80) {
            std::size_t j = i;
            while (j < lowered.size()) {
                unsigned char cc = static_cast<unsigned char>(lowered[j]);
                if (is_ascii_letter(cc) || cc >= 0x80) ++j;
                else break;
            }
            pre.emplace_back(lowered.substr(i, j - i));
            i = j;
            continue;
        }

        // Single digit per token (CLIP intentionally splits multi-digit numbers).
        if (is_ascii_digit(c)) {
            pre.emplace_back(1, static_cast<char>(c));
            ++i;
            continue;
        }

        // Other run: punctuation, symbols, etc. Stop at whitespace, letters, digits.
        {
            std::size_t j = i;
            while (j < lowered.size()) {
                unsigned char cc = static_cast<unsigned char>(lowered[j]);
                if (is_ascii_whitespace(cc) || is_ascii_letter(cc) || is_ascii_digit(cc) || cc >= 0x80) break;
                ++j;
            }
            if (j > i) {
                pre.emplace_back(lowered.substr(i, j - i));
                i = j;
            } else {
                ++i;
            }
        }
    }
    return pre;
}

std::vector<std::string> ClipBPE::bpe_merge(std::vector<std::string> word) const {
    if (word.size() < 2) return word;

    auto get_pairs = [](const std::vector<std::string>& w) {
        std::set<std::pair<std::string, std::string>> p;
        for (std::size_t i = 1; i < w.size(); ++i) p.emplace(w[i - 1], w[i]);
        return p;
    };

    while (true) {
        auto pairs = get_pairs(word);
        if (pairs.empty()) break;

        // Find the pair with the lowest merge rank.
        const std::pair<std::string, std::string>* best = nullptr;
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        for (const auto& p : pairs) {
            auto it = merge_ranks_.find(p.first + " " + p.second);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best = &p;
            }
        }
        if (!best) break;

        std::vector<std::string> next;
        next.reserve(word.size());
        std::size_t i = 0;
        while (i < word.size()) {
            if (i + 1 < word.size() && word[i] == best->first && word[i + 1] == best->second) {
                next.push_back(best->first + best->second);
                i += 2;
            } else {
                next.push_back(word[i]);
                ++i;
            }
        }
        word = std::move(next);
        if (word.size() == 1) break;
    }
    return word;
}

ClipBPE ClipBPE::load(const std::filesystem::path& vocab_json,
                      const std::filesystem::path& merges_txt) {
    ClipBPE bpe;

    {
        std::ifstream f(vocab_json);
        if (!f) throw std::runtime_error("cannot open " + vocab_json.string());
        nlohmann::json v;
        f >> v;
        for (auto it = v.begin(); it != v.end(); ++it) {
            bpe.vocab_.emplace(it.key(), it.value().get<int32_t>());
        }
    }

    {
        std::ifstream f(merges_txt);
        if (!f) throw std::runtime_error("cannot open " + merges_txt.string());
        std::string line;
        int32_t rank = 0;
        std::getline(f, line);
        // First line is "#version: 0.2" header, skip if so.
        if (line.empty() || line[0] != '#') {
            // Treat as a real merge.
            bpe.merge_ranks_.emplace(line, rank++);
        }
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            bpe.merge_ranks_.emplace(line, rank++);
        }
    }

    if (bpe.vocab_.size() != static_cast<std::size_t>(kVocabSize)) {
        throw std::runtime_error("CLIP vocab size mismatch: " + std::to_string(bpe.vocab_.size()));
    }
    return bpe;
}

std::vector<int32_t> ClipBPE::encode(std::string_view text) const {
    std::vector<int32_t> ids;
    const auto& b2u = byte_to_unicode();

    auto pre = pretokenize(text);
    for (const auto& tok : pre) {
        // Convert the pre-token's bytes to the "byte-mapped char" representation,
        // then append "</w>" to the LAST char to mark word end (CLIP-specific).
        std::vector<std::string> chars;
        chars.reserve(tok.size());
        for (unsigned char c : tok) {
            auto it = b2u.find(c);
            chars.push_back(it != b2u.end() ? it->second : std::string{static_cast<char>(c)});
        }
        if (chars.empty()) continue;
        chars.back() += "</w>";

        // Apply BPE merges.
        auto merged = bpe_merge(std::move(chars));

        // Look up final tokens in vocab.
        for (const auto& sym : merged) {
            auto it = vocab_.find(sym);
            if (it != vocab_.end()) {
                ids.push_back(it->second);
            } else {
                // OOV: encode by individual byte-mapped chars
                // (CLIP doesn't actually have a true OOV; vocab covers all single chars).
                // Fall back to <|endoftext|> as a defensive measure.
                ids.push_back(kEOS);
            }
        }
    }
    return ids;
}

// -------- A1111 prompt parser --------

std::vector<PromptFragment> parse_attention(std::string_view prompt) {
    // Direct port of A1111's prompt_parser.parse_prompt_attention behavior:
    // tokenize the input with a regex-like scanner, then walk with a stack
    // of (start_index_into_output, base_weight) frames.

    std::vector<PromptFragment> out;
    std::vector<std::pair<std::size_t, float>> round_brackets; // for (...)
    std::vector<std::size_t> square_brackets;                  // for [...]
    constexpr float kRoundMult = 1.1f;
    constexpr float kSquareMult = 1.0f / 1.1f;

    auto multiply_range = [&](std::size_t start, float factor) {
        for (std::size_t i = start; i < out.size(); ++i) out[i].weight *= factor;
    };

    auto emit_text = [&](std::string s, float w) {
        if (s.empty()) return;
        // Split on "BREAK " or trailing "BREAK" to emit BREAK sentinels.
        std::size_t pos = 0;
        while (true) {
            auto br = s.find("BREAK", pos);
            if (br == std::string::npos) break;
            // BREAK must be a whole word (boundary on both sides).
            bool left_ok = (br == 0) || !std::isalnum(static_cast<unsigned char>(s[br - 1]));
            bool right_ok = (br + 5 == s.size()) || !std::isalnum(static_cast<unsigned char>(s[br + 5]));
            if (left_ok && right_ok) {
                if (br > pos) out.push_back({s.substr(pos, br - pos), w});
                out.push_back({"BREAK", -1.0f});
                pos = br + 5;
            } else {
                pos = br + 5;
            }
        }
        if (pos < s.size()) out.push_back({s.substr(pos), w});
    };

    std::size_t i = 0;
    float weight_cursor = 1.0f;
    std::string buf;

    auto flush = [&]() {
        if (!buf.empty()) { emit_text(buf, weight_cursor); buf.clear(); }
    };

    while (i < prompt.size()) {
        char c = prompt[i];

        // Escape sequences: \( \) \[ \] \\ produce literal char.
        if (c == '\\' && i + 1 < prompt.size()) {
            char nx = prompt[i + 1];
            if (nx == '(' || nx == ')' || nx == '[' || nx == ']' || nx == '\\') {
                buf.push_back(nx);
                i += 2;
                continue;
            }
        }

        if (c == '(') {
            flush();
            round_brackets.push_back({out.size(), 1.0f /*placeholder*/});
            ++i;
            continue;
        }
        if (c == '[') {
            flush();
            square_brackets.push_back(out.size());
            ++i;
            continue;
        }
        // ":<float>)" — explicit weight close.
        if (c == ':' && !round_brackets.empty()) {
            // Parse a float and require ')' after possible whitespace.
            std::size_t j = i + 1;
            while (j < prompt.size() && (prompt[j] == ' ' || prompt[j] == '\t')) ++j;
            std::size_t num_start = j;
            if (j < prompt.size() && (prompt[j] == '+' || prompt[j] == '-')) ++j;
            while (j < prompt.size() && (std::isdigit(static_cast<unsigned char>(prompt[j])) || prompt[j] == '.')) ++j;
            std::size_t num_end = j;
            while (j < prompt.size() && (prompt[j] == ' ' || prompt[j] == '\t')) ++j;
            if (num_end > num_start && j < prompt.size() && prompt[j] == ')') {
                flush();
                float w = std::stof(std::string(prompt.substr(num_start, num_end - num_start)));
                auto frame = round_brackets.back();
                round_brackets.pop_back();
                multiply_range(frame.first, w);
                i = j + 1;
                continue;
            }
        }
        if (c == ')' && !round_brackets.empty()) {
            flush();
            auto frame = round_brackets.back();
            round_brackets.pop_back();
            multiply_range(frame.first, kRoundMult);
            ++i;
            continue;
        }
        if (c == ']' && !square_brackets.empty()) {
            flush();
            auto start = square_brackets.back();
            square_brackets.pop_back();
            multiply_range(start, kSquareMult);
            ++i;
            continue;
        }

        buf.push_back(c);
        ++i;
    }
    flush();

    // A1111 parity: any brackets still open at end-of-string still apply their
    // default multiplier to everything from the open position onward (the
    // `for pos in round_brackets/square_brackets` tail of parse_prompt_attention).
    for (const auto& frame : round_brackets) multiply_range(frame.first, kRoundMult);
    for (std::size_t start : square_brackets) multiply_range(start, kSquareMult);

    // Coalesce adjacent fragments with equal weight (and not separated by BREAK).
    std::vector<PromptFragment> merged;
    for (auto& f : out) {
        if (!merged.empty() && f.text != "BREAK" && merged.back().text != "BREAK"
            && std::abs(merged.back().weight - f.weight) < 1e-6f) {
            merged.back().text += f.text;
        } else {
            merged.push_back(std::move(f));
        }
    }
    if (merged.empty()) merged.push_back({"", 1.0f});
    return merged;
}

std::vector<PromptChunk> build_chunks(
    const std::vector<PromptFragment>& fragments,
    const ClipBPE& bpe,
    PadTokenPolicy pad_policy)
{
    constexpr int kContent = 75;
    constexpr int kTotal = 77;

    auto pad_token = [&]() -> int32_t {
        return pad_policy == PadTokenPolicy::EOS ? ClipBPE::kEOS : 0;
    };

    std::vector<PromptChunk> chunks;

    // Current chunk being filled.
    std::vector<int32_t> cur_tokens;
    std::vector<float>   cur_weights;
    cur_tokens.reserve(kContent);
    cur_weights.reserve(kContent);

    auto finalize = [&]() {
        PromptChunk c;
        c.tokens.reserve(kTotal);
        c.weights.reserve(kTotal);
        c.tokens.push_back(ClipBPE::kBOS); c.weights.push_back(1.0f);
        for (std::size_t i = 0; i < cur_tokens.size() && i < static_cast<std::size_t>(kContent); ++i) {
            c.tokens.push_back(cur_tokens[i]);
            c.weights.push_back(cur_weights[i]);
        }
        // EOS (the first pad slot is always EOS regardless of policy).
        c.tokens.push_back(ClipBPE::kEOS); c.weights.push_back(1.0f);
        while (c.tokens.size() < static_cast<std::size_t>(kTotal)) {
            c.tokens.push_back(pad_token());
            c.weights.push_back(1.0f);
        }
        chunks.push_back(std::move(c));
        cur_tokens.clear();
        cur_weights.clear();
    };

    auto add_run = [&](const std::vector<int32_t>& ids, float weight) {
        for (std::size_t k = 0; k < ids.size(); ++k) {
            if (static_cast<int>(cur_tokens.size()) >= kContent) {
                // Try to find a safe break point — last comma token (4,) in this chunk.
                // CLIP's vocab id for "," is found by encoding ","; we cache it.
                static const int32_t comma_id = [&]() {
                    auto v = bpe.encode(",");
                    return v.empty() ? -1 : v.back();
                }();
                int back_idx = -1;
                if (comma_id >= 0) {
                    for (int j = static_cast<int>(cur_tokens.size()) - 1; j >= 0; --j) {
                        if (cur_tokens[j] == comma_id) { back_idx = j; break; }
                    }
                }
                // A1111 only backtracks to the last comma when the tail after
                // it is within opts.comma_padding_backtrack (default 20) tokens;
                // a comma further back than that is left split at the chunk
                // boundary. Match that so multi-chunk prompts break identically.
                constexpr int kCommaPaddingBacktrack = 20;
                if (back_idx >= 0 && back_idx + 1 < static_cast<int>(cur_tokens.size())
                    && (static_cast<int>(cur_tokens.size()) - 1 - back_idx) <= kCommaPaddingBacktrack) {
                    // Split: keep [0..back_idx] in current chunk, move rest to next.
                    std::vector<int32_t> spill_t(cur_tokens.begin() + back_idx + 1, cur_tokens.end());
                    std::vector<float>   spill_w(cur_weights.begin() + back_idx + 1, cur_weights.end());
                    cur_tokens.resize(back_idx + 1);
                    cur_weights.resize(back_idx + 1);
                    finalize();
                    cur_tokens = std::move(spill_t);
                    cur_weights = std::move(spill_w);
                } else {
                    finalize();
                }
            }
            cur_tokens.push_back(ids[k]);
            cur_weights.push_back(weight);
        }
    };

    for (const auto& frag : fragments) {
        if (frag.text == "BREAK" && frag.weight < 0.0f) {
            finalize();
            continue;
        }
        if (frag.text.empty()) continue;
        // Prepend a space if joining to an existing partial chunk's last
        // token (this mimics A1111's behavior — fragments are concatenated).
        std::string text_to_encode = frag.text;
        auto ids = bpe.encode(text_to_encode);
        add_run(ids, frag.weight);
    }
    if (!cur_tokens.empty()) finalize();
    if (chunks.empty()) {
        // Empty prompt: still emit one chunk with just BOS+EOS+pads.
        cur_tokens.clear(); cur_weights.clear();
        finalize();
    }
    return chunks;
}

}  // namespace foxburrow
