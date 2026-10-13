#include "foxburrow/tokenization.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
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
        for (std::size_t i = start; i < out.size(); ++i) {
            out[i].weight *= factor;
            // Saturate rather than overflow to inf. Accumulating 1.1 per nesting
            // level reaches FLT_MAX at 931 levels (~1862 typed characters), and
            // an inf weight poisons every consumer of PromptFragment. NOTE this
            // does NOT protect anima: cosmos_dit.cpp:392 still casts the weight
            // to fp16 (.to(x.dtype())) with no renorm, so anima keeps the
            // depth-~117 cliff regardless of this saturation — removing that
            // cast is a separate change with its own audit, because there the
            // absolute scale is load-bearing. FLT_MAX is a dtype bound, not a
            // cap on emphasis — the weight's MEANING is unchanged for any
            // prompt a human writes, and A1111 deliberately has no cap, so
            // this is finiteness hygiene rather than a policy divergence.
            if (!std::isfinite(out[i].weight))
                out[i].weight = std::copysign(std::numeric_limits<float>::max(),
                                              out[i].weight);
        }
    };

    auto emit_text = [&](std::string s, float w) {
        if (s.empty()) return;
        // Split on "BREAK " or trailing "BREAK" to emit BREAK sentinels.
        std::size_t pos = 0;      // EMIT cursor: start of not-yet-emitted text
        std::size_t search = 0;   // SEARCH cursor: where to look for the next "BREAK"
        while (true) {
            auto br = s.find("BREAK", search);
            if (br == std::string::npos) break;
            // BREAK must be a whole word (boundary on both sides).
            bool left_ok = (br == 0) || !std::isalnum(static_cast<unsigned char>(s[br - 1]));
            bool right_ok = (br + 5 == s.size()) || !std::isalnum(static_cast<unsigned char>(s[br + 5]));
            if (left_ok && right_ok) {
                if (br > pos) out.push_back({s.substr(pos, br - pos), w});
                out.push_back({"BREAK", -1.0f});
                pos = br + 5;
                search = br + 5;
            } else {
                // A non-word "BREAK" (e.g. "BREAKING"): skip it for searching only —
                // do NOT advance the emit cursor, or the text up to here (and the
                // matched substring itself) is silently deleted.
                search = br + 5;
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
                // Guard the float parse: a degenerate weight like `(foo:.)` or
                // `(foo:+)` reaches here (num_end>num_start) but is not a valid
                // float, so std::stof would throw and kill the whole job. Fall
                // back to the default weight (1.0) on parse failure, matching
                // A1111/Forge's lenient behavior. Valid weights (e.g. 1.3) are
                // parsed exactly as before.
                float w = 1.0f;
                try {
                    std::size_t consumed = 0;
                    std::string num(prompt.substr(num_start, num_end - num_start));
                    float parsed = std::stof(num, &consumed);
                    if (consumed == num.size()) w = parsed;
                } catch (const std::exception&) {
                    w = 1.0f;
                }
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

// -------- A1111/Forge prompt scheduling + alternation + composable (AND) --------
//
// Reimplements modules/prompt_parser.py's lark schedule grammar via recursive
// descent: get_learned_conditioning_prompt_schedules (collect_steps + at_step),
// parse_prompt_attention's sibling. Only `[...]` carries scheduling/alternation;
// `(...)` and emphasis `[...]` are preserved literally (parse_attention resolves
// them later). Malformed brackets degrade to literal text (lark's start-rule
// fallback), and any hard failure returns a single {steps, prompt} entry
// (A1111's `except LarkError`).

namespace {

std::string sched_trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

// SIGNED_NUMBER: [+-]?(\d+\.?|\d*\.\d+). Sets has_dot when a '.' is present.
bool sched_is_number(const std::string& t, bool& has_dot) {
    if (t.empty()) return false;
    size_t i = 0;
    if (t[0] == '+' || t[0] == '-') ++i;
    bool digit = false, dot = false;
    for (; i < t.size(); ++i) {
        char c = t[i];
        if (std::isdigit(static_cast<unsigned char>(c))) digit = true;
        else if (c == '.') { if (dot) return false; dot = true; }
        else return false;
    }
    has_dot = dot;
    return digit;
}

// Index of the close bracket matching the opener at `open_pos`, respecting
// nested () and [] and skipping escaped chars; npos if unbalanced/mismatched.
std::size_t sched_find_matching(const std::string& s, std::size_t open_pos) {
    const char close = (s[open_pos] == '(') ? ')' : ']';
    int depth = 0;
    for (std::size_t i = open_pos; i < s.size(); ++i) {
        char c = s[i];
        if (c == '\\') { ++i; continue; }
        if (c == '(' || c == '[') ++depth;
        else if (c == ')' || c == ']') {
            if (--depth == 0) return (c == close) ? i : std::string::npos;
            if (depth < 0) return std::string::npos;
        }
    }
    return std::string::npos;
}

// Split on a separator that appears at bracket-depth 0 (escapes skipped).
std::vector<std::string> sched_split_toplevel(const std::string& s, char sep) {
    std::vector<std::string> parts;
    std::string cur;
    int depth = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (c == '\\' && i + 1 < s.size()) { cur += c; cur += s[i + 1]; ++i; continue; }
        if (c == '(' || c == '[') ++depth;
        else if (c == ')' || c == ']') { if (depth > 0) --depth; }
        if (depth == 0 && c == sep) { parts.push_back(cur); cur.clear(); }
        else cur += c;
    }
    parts.push_back(cur);
    return parts;
}

struct SNode {
    enum Kind { Plain, Sched, Alt, Emph } kind = Plain;
    std::string text;                                  // Plain
    std::vector<SNode> before, after;                  // Sched
    int when = 0;                                      // Sched
    std::vector<std::vector<SNode>> opts;              // Alt
    std::string eo, ec;                                // Emph open/close
    std::vector<SNode> inner, inner2;                  // Emph
    bool has_mid = false;                              // Emph (a:b)
};
using SSeq = std::vector<SNode>;

// Scheduling context: total steps + the int/float offsets Forge applies for
// the hires reschedule (base: 0/0; hires: base_steps/1.0). collected gathers
// the step boundaries.
struct SchedCtx {
    int steps;
    int int_offset;
    double flt_offset;
    std::set<int> collected;
    // RECURSION DEPTH — the prompt parser descends once per '(' / '[' nesting
    // level and nothing bounded it. Measured: ~11k levels (a ~24 KB prompt)
    // returns, ~12k SIGSEGVs an 8 MiB thread stack. Prompt text is END-USER
    // content forwarded by the bot, there is no prompt-length limit anywhere in
    // the tree, and the WS/HTTP body cap is 64 MiB — so any user could kill the
    // daemon with one message. A stack overflow is not catchable, so
    // parse_prompt_schedule's catch(...) does nothing: the SIGSEGV lands on a
    // GpuRunner thread and takes every in-flight job on every card with it.
    //
    // 64 is far past anything a human writes (A1111 prompts nest 2-3 deep) and
    // far below the limit. Past it the text is passed through as PLAIN, which
    // degrades an absurd prompt to literal text rather than failing the job.
    int depth = 0;
    bool depth_exceeded = false;
};

inline constexpr int kMaxPromptNestDepth = 64;

// RAII depth guard: increments on entry, decrements on exit, and reports
// whether this level is still within the cap.
struct SchedDepth {
    SchedCtx& c;
    explicit SchedDepth(SchedCtx& ctx) : c(ctx) { ++c.depth; }
    ~SchedDepth() { --c.depth; }
    bool ok() const {
        if (c.depth <= kMaxPromptNestDepth) return true;
        c.depth_exceeded = true;
        return false;
    }
};

SSeq sched_parse_seq(const std::string& s, SchedCtx& ctx);

SNode sched_analyze_bracket(const std::string& content, SchedCtx& ctx) {
    SNode n;
    // Past the nesting cap, stop descending and keep the text verbatim.
    SchedDepth _d(ctx);
    if (!_d.ok()) { n.kind = SNode::Plain; n.text = content; return n; }
    // alternate: [a|b|c] (at least one top-level '|')
    if (sched_split_toplevel(content, '|').size() > 1) {
        n.kind = SNode::Alt;
        for (auto& part : sched_split_toplevel(content, '|'))
            n.opts.push_back(sched_parse_seq(part, ctx));
        for (int t = 1; t <= ctx.steps; ++t) ctx.collected.insert(t);
        return n;
    }
    // scheduled: [a:b:N] / [b:N] / [a::N] (last colon-segment is a NUMBER)
    auto segs = sched_split_toplevel(content, ':');
    if (segs.size() == 2 || segs.size() == 3) {
        std::string num = sched_trim(segs.back());
        bool has_dot = false;
        if (sched_is_number(num, has_dot)) {
            n.kind = SNode::Sched;
            double v = std::stod(num);
            // Forge get_learned_conditioning_prompt_schedules conversion:
            //   has '.': (v - flt_offset) * steps    int: (v - int_offset)
            if (has_dot) v = (v - ctx.flt_offset) * static_cast<double>(ctx.steps);
            else         v = (v - static_cast<double>(ctx.int_offset));
            // Clamp in DOUBLE space, before the narrowing. `v` comes from
            // std::stod on user prompt text and is unbounded, and converting an
            // out-of-range double to int is UB — on x86-64 it yields INT_MIN,
            // which makes `when` hugely negative and INVERTS the schedule
            // ([a:b:99999999999] would apply b from step 0 instead of never).
            // Clamping after the cast, as `std::min(steps, (int)v)` did, is too
            // late. This also pins NaN to 0, since every comparison with NaN is
            // false and the first branch catches it.
            double vc = v;
            if (!(vc > 0.0))                                  vc = 0.0;
            if (vc > static_cast<double>(ctx.steps))          vc = static_cast<double>(ctx.steps);
            const int when = static_cast<int>(vc);
            n.when = when;
            if (when >= 1) ctx.collected.insert(when);
            if (segs.size() == 3) {
                n.before = sched_parse_seq(segs[0], ctx);
                n.after  = sched_parse_seq(segs[1], ctx);
            } else {
                n.after  = sched_parse_seq(segs[0], ctx);  // before empty
            }
            return n;
        }
    }
    // emphasized [content] — literal passthrough (parse_attention deemphasises later)
    n.kind = SNode::Emph; n.eo = "["; n.ec = "]";
    n.inner = sched_parse_seq(content, ctx);
    return n;
}

SSeq sched_parse_seq(const std::string& s, SchedCtx& ctx) {
    SSeq out;
    // Past the nesting cap, hand the remaining text back as PLAIN rather than
    // descending further — see kMaxPromptNestDepth.
    SchedDepth _d(ctx);
    if (!_d.ok()) {
        SNode p; p.kind = SNode::Plain; p.text = s;
        out.push_back(std::move(p));
        return out;
    }
    std::string buf;
    auto flush = [&]() {
        if (!buf.empty()) { SNode p; p.kind = SNode::Plain; p.text = buf; out.push_back(std::move(p)); buf.clear(); }
    };
    std::size_t i = 0;
    while (i < s.size()) {
        char c = s[i];
        if (c == '\\' && i + 1 < s.size()) { buf += c; buf += s[i + 1]; i += 2; continue; }
        if (c == '(') {
            std::size_t j = sched_find_matching(s, i);
            if (j == std::string::npos) { buf += '('; ++i; continue; }
            flush();
            std::string inner = s.substr(i + 1, j - i - 1);
            SNode n; n.kind = SNode::Emph; n.eo = "("; n.ec = ")";
            auto cp = sched_split_toplevel(inner, ':');
            if (cp.size() >= 2) {   // (a:b) form — only the first colon splits
                n.has_mid = true;
                n.inner = sched_parse_seq(cp[0], ctx);
                std::string rest;
                for (std::size_t k = 1; k < cp.size(); ++k) { if (k > 1) rest += ':'; rest += cp[k]; }
                n.inner2 = sched_parse_seq(rest, ctx);
            } else {
                n.inner = sched_parse_seq(inner, ctx);
            }
            out.push_back(std::move(n)); i = j + 1; continue;
        }
        if (c == '[') {
            std::size_t j = sched_find_matching(s, i);
            if (j == std::string::npos) { buf += '['; ++i; continue; }
            flush();
            out.push_back(sched_analyze_bracket(s.substr(i + 1, j - i - 1), ctx));
            i = j + 1; continue;
        }
        buf += c; ++i;
    }
    flush();
    return out;
}

void sched_render(const SSeq& seq, int step, std::string& out);
void sched_render_node(const SNode& n, int step, std::string& out) {
    switch (n.kind) {
        case SNode::Plain: out += n.text; break;
        case SNode::Sched: sched_render(step <= n.when ? n.before : n.after, step, out); break;
        case SNode::Alt: {
            if (n.opts.empty()) break;
            int m = static_cast<int>(n.opts.size());
            int idx = ((step - 1) % m + m) % m;
            sched_render(n.opts[idx], step, out);
            break;
        }
        case SNode::Emph:
            out += n.eo;
            sched_render(n.inner, step, out);
            if (n.has_mid) { out += ':'; sched_render(n.inner2, step, out); }
            out += n.ec;
            break;
    }
}
void sched_render(const SSeq& seq, int step, std::string& out) {
    for (const auto& n : seq) sched_render_node(n, step, out);
}

}  // namespace

std::vector<ScheduledPrompt> parse_prompt_schedule(std::string_view prompt, int steps,
                                                   int int_offset, double flt_offset) {
    if (steps < 1) steps = 1;
    const std::string p(prompt);
    try {
        SchedCtx ctx{steps, int_offset, flt_offset, {}};
        SSeq root = sched_parse_seq(p, ctx);
        if (ctx.depth_exceeded) {
            // Say so: the request still runs, but part of the prompt was taken
            // literally rather than as scheduling/alternation syntax.
            spdlog::warn("prompt-schedule: nesting deeper than {} — the remainder was "
                         "treated as literal text. (Before this cap, a prompt nested "
                         "~12k deep overflowed the stack and killed the daemon.)",
                         kMaxPromptNestDepth);
        }
        ctx.collected.insert(steps);
        std::vector<ScheduledPrompt> res;
        for (int t : ctx.collected) {
            if (t < 1 || t > steps) continue;
            std::string txt;
            sched_render(root, t, txt);
            res.push_back({t, std::move(txt)});
        }
        if (res.empty()) res.push_back({steps, p});
        return res;
    } catch (...) {
        return {{steps, p}};
    }
}

std::vector<ComposableSubprompt> parse_composable(std::string_view prompt) {
    const std::string p(prompt);
    // Split on the AND keyword (\bAND\b).
    std::vector<std::string> subs;
    std::size_t start = 0, pos = 0;
    while (true) {
        std::size_t a = p.find("AND", pos);
        if (a == std::string::npos) break;
        bool lb = (a == 0) || !std::isalnum(static_cast<unsigned char>(p[a - 1]));
        bool rb = (a + 3 >= p.size()) || !std::isalnum(static_cast<unsigned char>(p[a + 3]));
        if (lb && rb) { subs.push_back(p.substr(start, a - start)); start = a + 3; pos = a + 3; }
        else pos = a + 3;
    }
    subs.push_back(p.substr(start));
    // Bounded before anything sizes itself from the count: each subprompt is a
    // separate CLIP-L + CLIP-G encode and an advanced-cond cache entry, and
    // every entry is padded up to the longest one's chunk count with real
    // forwards — so subprompts multiply chunks. Both were unbounded against a
    // single-encode reservation.
    if (subs.size() > kMaxComposableSubprompts)
        throw std::runtime_error(
            "prompt has " + std::to_string(subs.size()) +
            " AND-separated subprompts, limit is " +
            std::to_string(kMaxComposableSubprompts));

    std::vector<ComposableSubprompt> res;
    for (const auto& sub : subs) {
        // A1111 re_weight: ^(.*?)(?:\s*:\s*NUMBER)?\s*$ — trailing ":weight".
        std::string tr = sub;
        std::size_t e = tr.size();
        while (e > 0 && std::isspace(static_cast<unsigned char>(tr[e - 1]))) --e;
        tr.resize(e);
        std::size_t colon = tr.rfind(':');
        if (colon != std::string::npos) {
            std::string num = sched_trim(tr.substr(colon + 1));
            bool has_dot = false;
            if (sched_is_number(num, has_dot)) {
                std::size_t te = colon;
                while (te > 0 && std::isspace(static_cast<unsigned char>(tr[te - 1]))) --te;
                // stof throws out_of_range on an absurd literal in user prompt
                // text (e.g. "1e999"); a bad weight is 1.0, not a failed job.
                float w = 1.0f;
                try { w = std::stof(num); } catch (const std::exception&) { w = 1.0f; }
                if (!std::isfinite(w)) w = 1.0f;
                res.push_back({tr.substr(0, te), w});
                continue;
            }
        }
        res.push_back({sub, 1.0f});
    }
    return res;
}

void require_computable_weights(const std::vector<ComposableSubprompt>& subprompts, double cfg_scale) {
    // (IEEE half precision's largest finite value)
    constexpr double kHalfMax = 65504.0;
    for (const auto& subprompt : subprompts) {
        const double factor = static_cast<double>(subprompt.weight) * cfg_scale;
        if (std::isfinite(factor) && std::abs(factor) <= kHalfMax) continue;
        // (a part with no weight of its own: the guidance scale alone is it)
        if (std::abs(subprompt.weight - 1.0f) <= 1e-6f)
            throw std::runtime_error(fmt::format(
                "invalid guidance scale {:g}: it is more than can be computed with.", cfg_scale));
        throw std::runtime_error(prompt_weight_refusal(subprompt.weight, cfg_scale));
    }
}

std::string prompt_weight_overflow(float weight, double cfg_scale) {
    return fmt::format(
        "invalid prompt weight {:g}: the number after the last ':' of the prompt (or of one of its AND parts) "
        "is read as that part's weight. At the guidance scale {:g} it pushed the picture's values beyond what "
        "can be computed, as it would on every attempt. Remove the ':' and the number, lower it, or write "
        "them some other way.",
        weight, cfg_scale);
}

std::string prompt_weight_refusal(float weight, double cfg_scale) {
    return fmt::format(
        "invalid prompt weight {:g}: the number after the last ':' of the prompt (or of one of its AND parts) "
        "is read as that part's weight, and {:g} times the guidance scale {:g} is more than a picture can be "
        "computed with. Remove the ':' and the number, or write them some other way.",
        weight, weight, cfg_scale);
}

std::vector<PromptChunk> build_chunks(
    const std::vector<PromptFragment>& fragments,
    const ClipBPE& bpe,
    PadTokenPolicy pad_policy,
    const std::vector<PromptEmbedding>& embeddings)
{
    constexpr int kContent = 75;
    constexpr int kTotal = 77;

    auto pad_token = [&]() -> int32_t {
        return pad_policy == PadTokenPolicy::EOS ? ClipBPE::kEOS : 0;
    };

    std::vector<PromptChunk> chunks;

    // Current chunk being filled. `cur_source` is parallel to the tokens: the
    // embedding and row a slot takes its vector from, or {-1, 0} for a token.
    std::vector<int32_t> cur_tokens;
    std::vector<float>   cur_weights;
    std::vector<std::array<int, 2>> cur_source;
    cur_tokens.reserve(kContent);
    cur_weights.reserve(kContent);
    cur_source.reserve(kContent);

    auto finalize = [&]() {
        PromptChunk c;
        c.tokens.reserve(kTotal);
        c.weights.reserve(kTotal);
        c.tokens.push_back(ClipBPE::kBOS); c.weights.push_back(1.0f);
        for (std::size_t i = 0; i < cur_tokens.size() && i < static_cast<std::size_t>(kContent); ++i) {
            if (cur_source[i][0] >= 0)
                c.overrides.push_back({static_cast<int>(c.tokens.size()), cur_source[i][0], cur_source[i][1]});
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
        cur_source.clear();
        // Bound the chunk count AS IT GROWS, not after. Chunks are the second
        // factor in the advanced-cond blow-up: the cache pads every entry up to
        // the longest entry's chunk count with real CLIP-L + CLIP-G forwards, so
        // cost is entries x chunks. Nothing capped either one, and the sequence
        // tensor is [1, 77*chunks, 2048] on the device. Throwing here stops the
        // work at the limit instead of building the whole thing first.
        if (chunks.size() > kMaxPromptChunks)
            throw std::runtime_error(
                "prompt exceeds " + std::to_string(kMaxPromptChunks) +
                " x 75-token chunks (" +
                std::to_string(kMaxPromptChunks * 75) + " tokens)");
    };

    // The comma token id belongs to THIS tokenizer: a function-local static
    // computed from whichever ClipBPE called first gave every other vocab the
    // wrong chunk split point.
    const int32_t comma_id = [&]() {
        auto v = bpe.encode(",");
        return v.empty() ? -1 : v.back();
    }();
    auto add_run = [&](const std::vector<int32_t>& ids, float weight) {
        for (std::size_t k = 0; k < ids.size(); ++k) {
            if (static_cast<int>(cur_tokens.size()) >= kContent) {
                // Try to find a safe break point — last comma token in this chunk.
                int back_idx = -1;
                if (comma_id >= 0) {
                    for (int j = static_cast<int>(cur_tokens.size()) - 1; j >= 0; --j) {
                        if (cur_tokens[j] == comma_id) { back_idx = j; break; }
                    }
                }
                // A1111/Forge only backtracks to the last comma when the tail
                // after it is within opts.comma_padding_backtrack (default 20)
                // tokens; a comma further back is left split at the boundary.
                // Forge's predicate is `len(chunk.tokens) - last_comma <= 20`
                // (sd_hijack_clip.py), where last_comma is the comma's index and
                // len == chunk_length (75) at overflow — i.e. NO `-1`. Match it
                // exactly so multi-chunk prompts break identically (foxburrow had
                // an off-by-one: it fired for a comma at index >=54 vs Forge >=55).
                constexpr int kCommaPaddingBacktrack = 20;
                if (back_idx >= 0 && back_idx + 1 < static_cast<int>(cur_tokens.size())
                    && (static_cast<int>(cur_tokens.size()) - back_idx) <= kCommaPaddingBacktrack) {
                    // Split: keep [0..back_idx] in current chunk, move rest to next.
                    std::vector<int32_t> spill_t(cur_tokens.begin() + back_idx + 1, cur_tokens.end());
                    std::vector<float>   spill_w(cur_weights.begin() + back_idx + 1, cur_weights.end());
                    std::vector<std::array<int, 2>> spill_s(cur_source.begin() + back_idx + 1, cur_source.end());
                    cur_tokens.resize(back_idx + 1);
                    cur_weights.resize(back_idx + 1);
                    cur_source.resize(back_idx + 1);
                    finalize();
                    cur_tokens = std::move(spill_t);
                    cur_weights = std::move(spill_w);
                    cur_source = std::move(spill_s);
                } else {
                    finalize();
                }
            }
            cur_tokens.push_back(ids[k]);
            cur_weights.push_back(weight);
            cur_source.push_back({-1, 0});
        }
    };
    // An embedding's slots go in together: when the chunk has no room for all
    // of them, it is closed first (A1111: "if len(chunk.tokens) + emb_len >
    // chunk_length: next_chunk()"). The token under a slot is never read, its
    // embedding is replaced; it is 0, which is no comma, so the chunk's comma
    // search never splits inside an embedding.
    auto add_embedding = [&](int index, float weight) {
        const int count = embeddings[static_cast<std::size_t>(index)].vectors;
        if (static_cast<int>(cur_tokens.size()) + count > kContent) finalize();
        for (int row = 0; row < count; ++row) {
            cur_tokens.push_back(0);
            cur_weights.push_back(weight);
            cur_source.push_back({index, row});
        }
    };
    // The embedding whose name the tokens spell at `at`, the longest when
    // several do; -1 when none. One that could not fit a chunk at all is
    // left as the text it is.
    auto embedding_at = [&](const std::vector<int32_t>& ids, std::size_t at) {
        int found = -1;
        std::size_t longest = 0;
        for (std::size_t e = 0; e < embeddings.size(); ++e) {
            const auto& name = embeddings[e].name_ids;
            if (name.empty() || name.size() <= longest || at + name.size() > ids.size()) continue;
            if (embeddings[e].vectors < 1 || embeddings[e].vectors > kContent) continue;
            if (!std::equal(name.begin(), name.end(), ids.begin() + static_cast<std::ptrdiff_t>(at))) continue;
            found = static_cast<int>(e);
            longest = name.size();
        }
        return found;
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
        if (embeddings.empty()) {
            add_run(ids, frag.weight);
            continue;
        }
        std::vector<int32_t> run;
        for (std::size_t at = 0; at < ids.size();) {
            const int found = embedding_at(ids, at);
            if (found < 0) {
                run.push_back(ids[at++]);
                continue;
            }
            add_run(run, frag.weight);
            run.clear();
            add_embedding(found, frag.weight);
            at += embeddings[static_cast<std::size_t>(found)].name_ids.size();
        }
        add_run(run, frag.weight);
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
