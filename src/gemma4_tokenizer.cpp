#include "foxburrow/gemma4_tokenizer.hpp"
#include "foxburrow/model_file_unreadable.hpp"   // model_file_version_now and the typed throws of a model file

#include "foxburrow/content_digest.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <queue>
#include <stdexcept>

namespace foxburrow {

namespace {

constexpr std::string_view kSpaceMarker = "\xE2\x96\x81";   // U+2581

// Length of the UTF-8 sequence led by `lead`, or 1 for a byte that cannot lead
// one (it is then taken as a character on its own and byte-fallbacks).
std::size_t utf8_length(unsigned char lead) {
    if (lead < 0x80) return 1;
    if ((lead & 0xE0) == 0xC0) return 2;
    if ((lead & 0xF0) == 0xE0) return 3;
    if ((lead & 0xF8) == 0xF0) return 4;
    return 1;
}

// One code point starting at `pos`, never running past the end and never
// swallowing a byte that is not a continuation byte.
std::size_t char_length(std::string_view s, std::size_t pos) {
    const std::size_t want = utf8_length(static_cast<unsigned char>(s[pos]));
    std::size_t n = 1;
    while (n < want && pos + n < s.size() && (static_cast<unsigned char>(s[pos + n]) & 0xC0) == 0x80) ++n;
    return n == want ? n : 1;
}

bool valid_utf8(std::string_view s) {
    for (std::size_t i = 0; i < s.size();) {
        const auto lead = static_cast<unsigned char>(s[i]);
        const std::size_t n = utf8_length(lead);
        if (n == 1 && lead >= 0x80) return false;
        if (i + n > s.size()) return false;
        std::uint32_t cp = n == 1 ? lead : n == 2 ? (lead & 0x1F) : n == 3 ? (lead & 0x0F) : (lead & 0x07);
        for (std::size_t k = 1; k < n; ++k) {
            const auto c = static_cast<unsigned char>(s[i + k]);
            if ((c & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (c & 0x3F);
        }
        // Overlong forms, surrogates and out-of-range values are invalid, as
        // Rust's String::from_utf8 (which the reference decoder uses) rules.
        if ((n == 2 && cp < 0x80) || (n == 3 && cp < 0x800) || (n == 4 && cp < 0x10000)) return false;
        if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += n;
    }
    return true;
}

// The decoder's ByteFallback rule for one run of consecutive byte pieces.
void flush_bytes(std::string& bytes, std::size_t count, std::string& out) {
    if (bytes.empty()) return;
    if (valid_utf8(bytes)) {
        out += bytes;
    } else {
        for (std::size_t i = 0; i < count; ++i) out += "\xEF\xBF\xBD";   // U+FFFD per byte piece
    }
    bytes.clear();
}

std::string replace_marker(std::string_view piece) {
    std::string out;
    out.reserve(piece.size());
    for (std::size_t i = 0; i < piece.size();) {
        if (piece.substr(i, kSpaceMarker.size()) == kSpaceMarker) {
            out += ' ';
            i += kSpaceMarker.size();
        } else {
            out += piece[i++];
        }
    }
    return out;
}

}  // namespace

Gemma4Tokenizer Gemma4Tokenizer::load(const std::filesystem::path& tokenizer_json,
                                      std::optional<FileVersion> expected_version) {
    const auto version = expected_version ? expected_version : model_file_version_now(tokenizer_json);
    const auto j = nlohmann::json::parse(read_versioned_text(tokenizer_json, *version));

    // Refuse anything but the pipeline this class implements: a silently
    // different normalizer or model would produce plausible, wrong ids.
    const auto& model = j.at("model");
    if (model.at("type") != "BPE" || !model.value("byte_fallback", false)
        || !model.at("dropout").is_null() || model.value("ignore_merges", false)
        || !model.at("continuing_subword_prefix").is_null() || !model.at("end_of_word_suffix").is_null())
        throw std::runtime_error("gemma4 tokenizer: unsupported model settings");
    const auto& normalizer = j.at("normalizer");
    if (normalizer.at("type") != "Replace" || normalizer.at("pattern").value("String", "") != " "
        || normalizer.at("content") != kSpaceMarker)
        throw std::runtime_error("gemma4 tokenizer: unsupported normalizer");
    const auto& pre = j.at("pre_tokenizer");
    if (pre.at("type") != "Split" || pre.at("pattern").value("String", "") != " ")
        throw std::runtime_error("gemma4 tokenizer: unsupported pre-tokenizer");

    Gemma4Tokenizer t;
    const auto& vocab = model.at("vocab");
    t.pieces_.resize(vocab.size());
    t.vocab_.reserve(vocab.size());
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        const auto id = it.value().get<std::int64_t>();
        if (id < 0 || static_cast<std::size_t>(id) >= t.pieces_.size() || !t.pieces_[static_cast<std::size_t>(id)].empty())
            throw std::runtime_error("gemma4 tokenizer: vocabulary ids are not a dense range");
        t.pieces_[static_cast<std::size_t>(id)] = it.key();
        t.vocab_.emplace(it.key(), static_cast<std::int32_t>(id));
    }
    if (t.pieces_.size() != static_cast<std::size_t>(gemma4::kVocabSize))
        throw std::runtime_error("gemma4 tokenizer: unexpected vocabulary size");

    for (int b = 0; b < 256; ++b) {
        char name[8];
        std::snprintf(name, sizeof name, "<0x%02X>", b);
        const auto found = t.vocab_.find(std::string_view(name));
        if (found == t.vocab_.end()) throw std::runtime_error("gemma4 tokenizer: byte piece missing");
        t.byte_ids_[static_cast<std::size_t>(b)] = found->second;
    }
    t.byte_first_ = t.byte_ids_[0];
    t.byte_last_ = t.byte_ids_[255];
    if (t.byte_last_ - t.byte_first_ != 255)
        throw std::runtime_error("gemma4 tokenizer: byte pieces are not contiguous");

    const auto& merges = model.at("merges");
    t.merges_.reserve(merges.size());
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const auto& m = merges[rank];
        std::string left, right;
        if (m.is_array()) {
            left = m.at(0).get<std::string>();
            right = m.at(1).get<std::string>();
        } else {
            const auto text = m.get<std::string>();
            const auto space = text.find(' ');
            if (space == std::string::npos) throw std::runtime_error("gemma4 tokenizer: malformed merge");
            left = text.substr(0, space);
            right = text.substr(space + 1);
        }
        const auto a = t.vocab_.find(left), b = t.vocab_.find(right), c = t.vocab_.find(left + right);
        if (a == t.vocab_.end() || b == t.vocab_.end() || c == t.vocab_.end())
            throw std::runtime_error("gemma4 tokenizer: merge names a piece outside the vocabulary");
        const auto key = (static_cast<std::uint64_t>(a->second) << 32) | static_cast<std::uint32_t>(b->second);
        // A pair listed twice keeps its LAST rank: the reference collects the
        // list into a hash map, where a later entry replaces an earlier one.
        t.merges_.insert_or_assign(key, Merge{static_cast<std::int32_t>(rank), c->second});
    }

    for (const auto& added : j.at("added_tokens")) {
        if (!added.value("special", false)) throw std::runtime_error("gemma4 tokenizer: non-special added token");
        if (added.value("normalized", true) || added.value("lstrip", false) || added.value("rstrip", false)
            || added.value("single_word", false))
            throw std::runtime_error("gemma4 tokenizer: unsupported added-token matching rule");
        const auto id = added.at("id").get<std::int32_t>();
        const auto content = added.at("content").get<std::string>();
        if (id < 0 || static_cast<std::size_t>(id) >= t.pieces_.size() || t.pieces_[static_cast<std::size_t>(id)] != content)
            throw std::runtime_error("gemma4 tokenizer: added token disagrees with the vocabulary");
        if (content.size() < 2 || content[0] != '<')
            throw std::runtime_error("gemma4 tokenizer: a special token that does not start with '<'");
        t.specials_.emplace_back(content, id);
        t.special_ids_.push_back(id);
        t.special_second_[static_cast<unsigned char>(content[1])] = true;
    }
    std::sort(t.special_ids_.begin(), t.special_ids_.end());
    std::stable_sort(t.specials_.begin(), t.specials_.end(),
                     [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    // At most one special can start at a byte, so refusing it (a literal
    // byte under it, encode) never leaves a shorter one to try instead.
    for (const auto& a : t.specials_)
        for (const auto& b : t.specials_)
            if (a.first.size() < b.first.size() && b.first.compare(0, a.first.size(), a.first) == 0)
                throw std::runtime_error("gemma4 tokenizer: special token " + a.first + " is a prefix of " + b.first);

    struct Expected { std::int32_t id; const char* content; };
    static constexpr Expected kExpected[] = {
        {gemma4::kPad, "<pad>"}, {gemma4::kEos, "<eos>"}, {gemma4::kBos, "<bos>"},
        {gemma4::kToolDecl, "<|tool>"}, {gemma4::kToolDeclEnd, "<tool|>"},
        {gemma4::kToolCall, "<|tool_call>"}, {gemma4::kToolCallEnd, "<tool_call|>"},
        {gemma4::kToolResponse, "<|tool_response>"}, {gemma4::kToolResponseEnd, "<tool_response|>"},
        {gemma4::kQuote, "<|\"|>"}, {gemma4::kThink, "<|think|>"},
        {gemma4::kChannel, "<|channel>"}, {gemma4::kChannelEnd, "<channel|>"},
        {gemma4::kTurn, "<|turn>"}, {gemma4::kTurnEnd, "<turn|>"},
        {gemma4::kImageBegin, "<|image>"}, {gemma4::kImage, "<|image|>"}, {gemma4::kImageEnd, "<image|>"},
    };
    for (const auto& e : kExpected) {
        if (!t.is_special(e.id) || t.pieces_[static_cast<std::size_t>(e.id)] != e.content)
            throw std::runtime_error(std::string("gemma4 tokenizer: special token mismatch for ") + e.content);
    }
    // (the KV manager finds a prompt's trailing system turns, and the reply's
    // own turn after them, by these)
    for (const auto& e : {Expected{gemma4::kRoleSystem, "system"}, Expected{gemma4::kRoleModel, "model"}}) {
        if (static_cast<std::size_t>(e.id) >= t.pieces_.size() || t.is_special(e.id)
            || t.pieces_[static_cast<std::size_t>(e.id)] != e.content)
            throw std::runtime_error(std::string("gemma4 tokenizer: \"") + e.content + "\" is not token " + std::to_string(e.id));
    }

    t.piece_text_.resize(t.pieces_.size());
    for (std::size_t id = 0; id < t.pieces_.size(); ++id) {
        const auto i = static_cast<std::int32_t>(id);
        if (const int b = t.byte_value(i); b >= 0)
            t.piece_text_[id] = std::string(1, static_cast<char>(b));
        else if (t.is_special(i))
            t.piece_text_[id] = t.pieces_[id];
        else
            t.piece_text_[id] = replace_marker(t.pieces_[id]);
    }
    return t;
}

bool Gemma4Tokenizer::is_special(std::int32_t id) const {
    return std::binary_search(special_ids_.begin(), special_ids_.end(), id);
}

int Gemma4Tokenizer::byte_value(std::int32_t id) const {
    return id >= byte_first_ && id <= byte_last_ ? id - byte_first_ : -1;
}

std::optional<std::int32_t> Gemma4Tokenizer::token_id(std::string_view piece) const {
    const auto found = vocab_.find(piece);
    if (found == vocab_.end()) return std::nullopt;
    return found->second;
}

const std::pair<std::string, std::int32_t>* Gemma4Tokenizer::special_at(std::string_view text, std::size_t pos) const {
    // Every special token starts with '<' (checked at load), then one of few bytes.
    if (text[pos] != '<' || pos + 1 >= text.size() || !special_second_[static_cast<unsigned char>(text[pos + 1])])
        return nullptr;
    for (const auto& special : specials_) {
        if (text.substr(pos, special.first.size()) == special.first) return &special;
    }
    return nullptr;
}

std::vector<std::int32_t> Gemma4Tokenizer::encode(std::string_view text) const {
    return encode(text, {});
}

std::vector<std::int32_t> Gemma4Tokenizer::encode(std::string_view text, std::span<const std::uint8_t> literal) const {
    if (!literal.empty() && literal.size() != text.size())
        throw std::invalid_argument("gemma4 tokenizer: one literal flag a byte is needed");
    std::vector<std::int32_t> out;
    out.reserve(text.size() / 3 + 8);
    std::size_t start = 0;
    for (std::size_t pos = 0; pos < text.size(); ++pos) {
        const auto* special = special_at(text, pos);
        if (!special) continue;
        if (!literal.empty()
            && std::any_of(literal.begin() + static_cast<std::ptrdiff_t>(pos),
                           literal.begin() + static_cast<std::ptrdiff_t>(pos + special->first.size()),
                           [](std::uint8_t flag) { return flag != 0; }))
            continue;
        encode_plain(text.substr(start, pos - start), out);
        out.push_back(special->second);
        pos += special->first.size() - 1;
        start = pos + 1;
    }
    encode_plain(text.substr(start), out);
    return out;
}

void Gemma4Tokenizer::encode_plain(std::string_view text, std::vector<std::int32_t>& out) const {
    if (text.empty()) return;
    std::string normalized;
    normalized.reserve(text.size() + text.size() / 4);
    for (const char c : text) {
        if (c == ' ') normalized += kSpaceMarker;
        else normalized += c;
    }
    bpe_word(normalized, out);
}

// The reference's Word::merge_all, step for step: a min-heap of candidate
// merges ordered by rank, then by position; an entry is discarded when its
// left symbol is gone, has no right neighbour, or no longer forms that pair.
void Gemma4Tokenizer::bpe_word(std::string_view word, std::vector<std::int32_t>& out) const {
    struct Symbol { std::int32_t id; std::int32_t prev; std::int32_t next; bool alive; };
    std::vector<Symbol> symbols;
    symbols.reserve(word.size());
    auto add = [&](std::int32_t id) {
        const auto index = static_cast<std::int32_t>(symbols.size());
        symbols.push_back({id, index - 1, index + 1, true});
    };
    for (std::size_t pos = 0; pos < word.size();) {
        const std::size_t n = char_length(word, pos);
        const auto found = vocab_.find(word.substr(pos, n));
        if (found != vocab_.end()) {
            add(found->second);
        } else {
            for (std::size_t k = 0; k < n; ++k)
                add(byte_ids_[static_cast<unsigned char>(word[pos + k])]);
        }
        pos += n;
    }
    if (symbols.empty()) return;
    symbols.back().next = -1;

    struct Candidate { std::int32_t rank; std::int32_t pos; std::int32_t merged; };
    auto later = [](const Candidate& a, const Candidate& b) {
        return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos;
    };
    std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)> queue(later);
    auto lookup = [&](std::int32_t left, std::int32_t right) -> const Merge* {
        const auto key = (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
        const auto found = merges_.find(key);
        return found == merges_.end() ? nullptr : &found->second;
    };
    for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
        if (const auto* m = lookup(symbols[i].id, symbols[i + 1].id))
            queue.push({m->rank, static_cast<std::int32_t>(i), m->merged});
    }
    while (!queue.empty()) {
        const Candidate top = queue.top();
        queue.pop();
        Symbol& left = symbols[static_cast<std::size_t>(top.pos)];
        if (!left.alive || left.next < 0) continue;
        Symbol& right = symbols[static_cast<std::size_t>(left.next)];
        const auto* current = lookup(left.id, right.id);
        if (!current || current->merged != top.merged) continue;
        left.id = top.merged;
        right.alive = false;
        left.next = right.next;
        if (right.next >= 0) symbols[static_cast<std::size_t>(right.next)].prev = top.pos;
        if (left.prev >= 0) {
            if (const auto* m = lookup(symbols[static_cast<std::size_t>(left.prev)].id, left.id))
                queue.push({m->rank, left.prev, m->merged});
        }
        if (left.next >= 0) {
            if (const auto* m = lookup(left.id, symbols[static_cast<std::size_t>(left.next)].id))
                queue.push({m->rank, top.pos, m->merged});
        }
    }
    for (const auto& s : symbols) {
        if (s.alive) out.push_back(s.id);
    }
}

std::string Gemma4Tokenizer::decode(std::span<const std::int32_t> ids, bool skip_special) const {
    std::string out, bytes;
    std::size_t byte_pieces = 0;
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= pieces_.size())
            throw std::out_of_range("gemma4 tokenizer: token id out of range");
        if (skip_special && is_special(id)) continue;
        if (const int b = byte_value(id); b >= 0) {
            bytes += static_cast<char>(b);
            ++byte_pieces;
            continue;
        }
        flush_bytes(bytes, byte_pieces, out);
        byte_pieces = 0;
        out += piece_text_[static_cast<std::size_t>(id)];
    }
    flush_bytes(bytes, byte_pieces, out);
    return out;
}

// A run of byte pieces is held until it ends, because the reference judges
// the whole run at once: valid UTF-8 is kept, anything else becomes U+FFFD
// per byte. Releasing a valid prefix early could disagree with that verdict.
std::string Gemma4Tokenizer::StreamDecoder::push(std::int32_t id) {
    if (id < 0 || static_cast<std::size_t>(id) >= tokenizer_->vocab_size())
        throw std::out_of_range("gemma4 tokenizer: token id out of range");
    if (skip_special_ && tokenizer_->is_special(id)) return {};
    if (const int b = tokenizer_->byte_value(id); b >= 0) {
        pending_ += static_cast<char>(b);
        return {};
    }
    std::string out;
    flush_bytes(pending_, pending_.size(), out);
    out += tokenizer_->piece_text(id);
    return out;
}

std::string Gemma4Tokenizer::StreamDecoder::finish() {
    std::string out;
    flush_bytes(pending_, pending_.size(), out);
    return out;
}

}  // namespace foxburrow
