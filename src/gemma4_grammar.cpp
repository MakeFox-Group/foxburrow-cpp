#include "foxburrow/gemma4_grammar.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <future>
#include <limits>
#include <stdexcept>
#include <vector>

namespace foxburrow::gemma4 {

namespace {

using Json = nlohmann::ordered_json;

// The compilers' cache bounds, from measured sizes over this vocabulary: a
// compiled JSON schema holds about 34 MiB of token mask tables (the bot's
// prompt-assist schema), a tool list about 130 KiB. The bot sends a handful
// of fixed schemas and one tool list; anything past the bound is compiled
// again when next used.
constexpr std::int64_t kTextCacheBytes = std::int64_t{256} << 20;
constexpr std::int64_t kToolCacheBytes = std::int64_t{64} << 20;

// Whitespace allowed in one gap of a JSON answer: deep pretty-printed
// indentation fits many times over.
constexpr int kMaxWhitespace = 64;

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// A special token's text in the tool-call vocabulary: two code points of
// plane 16 (private use), from the id. Grammar text never allows plane 16, so
// these tokens match only where a grammar names them by id.
std::string special_text(std::int32_t id) {
    std::string out;
    append_utf8(out, 0x100000u + (static_cast<std::uint32_t>(id) >> 16));
    append_utf8(out, 0x100000u + (static_cast<std::uint32_t>(id) & 0xFFFFu));
    return out;
}

std::unique_ptr<xgrammar::GrammarCompiler> make_compiler(const Gemma4Tokenizer& tokenizer, bool name_specials) {
    std::vector<std::string> vocab(tokenizer.vocab_size());
    for (std::size_t id = 0; id < vocab.size(); ++id) {
        const auto i = static_cast<std::int32_t>(id);
        if (!tokenizer.is_special(i)) vocab[id] = tokenizer.piece_text(i);
        else if (name_specials) vocab[id] = special_text(i);
    }
    const xgrammar::TokenizerInfo info(vocab, xgrammar::VocabType::RAW, kVocabSize,
                                       std::vector<std::int32_t>{kEos, kTurnEnd}, false);
    return std::make_unique<xgrammar::GrammarCompiler>(info, 8, true, name_specials ? kToolCacheBytes : kTextCacheBytes);
}

// ---- Tool-call grammar --------------------------------------------------------
//
// Gemma writes a call as <|tool_call>call:NAME{key:value,...}<tool_call|>
// (§2B): strings between <|"|> tokens, bare keys, true/false/null, numbers
// and [a,b] arrays, no spaces. Keys come in the order the template renders
// them everywhere the model has seen them (Jinja dictsort: by key,
// case-insensitively); required keys must be present, optional ones may be
// left out. Additional keys are refused for an object with declared
// properties; an object without any takes any keys.

// Text no grammar of ours allows as characters: the special tokens' plane.
constexpr const char* kTextChar = R"([^\U00100000-\U0010FFFF])";

std::string literal(std::string_view s) {
    std::string out = "\"";
    for (const unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char hex[8];
                    std::snprintf(hex, sizeof hex, "\\x%02X", c);
                    out += hex;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out + "\"";
}

// xgrammar's error text without its log prefix ("[time] file:line: ").
std::string reason(const std::exception& e) {
    std::string s = e.what();
    if (!s.empty() && s[0] == '[') {
        if (const auto bracket = s.find("] "); bracket != std::string::npos) {
            if (const auto colon = s.find(": ", bracket + 2); colon != std::string::npos) s = s.substr(colon + 2);
        }
    }
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
}

std::string ascii_lower(std::string s) {
    for (auto& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}

// An object's members in the template's order (Jinja dictsort: by key,
// case-insensitively, stable).
std::vector<std::pair<std::string, const Json*>> sorted_members(const Json& object) {
    std::vector<std::pair<std::string, const Json*>> members;
    for (auto it = object.begin(); it != object.end(); ++it) members.emplace_back(it.key(), &it.value());
    std::stable_sort(members.begin(), members.end(),
                     [](const auto& a, const auto& b) { return ascii_lower(a.first) < ascii_lower(b.first); });
    return members;
}

// A schema's count bound (minLength, maxItems, ...): a non-negative integer,
// or `fallback` when absent.
std::int64_t bound(const Json& schema, const char* key, std::int64_t fallback, const std::string& where) {
    if (!schema.contains(key)) return fallback;
    const auto& v = schema[key];
    if (!v.is_number_integer() || v.get<std::int64_t>() < 0 || v.get<std::int64_t>() > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("tools: " + where + ": " + key + " must be a non-negative integer");
    return v.get<std::int64_t>();
}

// The {lo,hi} repetition of an element (xgrammar repeats natively, without
// expanding the element hi times). Refuses hi < lo.
std::string repeat(std::int64_t lo, std::int64_t hi, const std::string& where) {
    if (hi >= 0 && hi < lo) throw std::invalid_argument("tools: " + where + ": the maximum is below the minimum");
    return "{" + std::to_string(lo) + "," + (hi >= 0 ? std::to_string(hi) : "") + "}";
}

class ToolGrammarWriter {
public:
    std::string rules;

    std::string add(const std::string& body) {
        auto name = "r" + std::to_string(next_++);
        rules += name + " ::= " + body + "\n";
        return name;
    }

    // Gemma's own syntax for one JSON value given as a constant.
    std::string constant(const Json& v) {
        if (v.is_string()) return "Token(52) " + literal(v.get<std::string>()) + " Token(52)";
        if (v.is_boolean()) return v.get<bool>() ? "\"true\"" : "\"false\"";
        if (v.is_null()) return "\"null\"";
        if (v.is_number()) return literal(v.dump());
        // Objects and arrays as constants: their values in Gemma syntax.
        if (v.is_array()) {
            std::string out = "\"[\"";
            for (std::size_t i = 0; i < v.size(); ++i) out += (i ? " \",\" " : " ") + constant(v[i]);
            return out + " \"]\"";
        }
        std::string out = "\"{\"";
        bool first = true;
        for (const auto& [key, value] : sorted_members(v)) {
            out += std::string(first ? " " : " \",\" ") + literal(key + ":") + " " + constant(*value);
            first = false;
        }
        return out + " \"}\"";
    }

    // A rule matching any value: for schemas that do not say.
    std::string any() {
        if (any_.empty()) {
            any_ = "gv";
            rules += "gv ::= gs | gn | go | ga | \"true\" | \"false\" | \"null\"\n";
            rules += std::string("gs ::= Token(52) ") + kTextChar + "* Token(52)\n";
            rules += "gn ::= \"-\"? [0-9]+ (\".\" [0-9]+)? ([eE] [+\\-]? [0-9]+)?\n";
            rules += "go ::= \"{\" (gk \":\" gv (\",\" gk \":\" gv)*)? \"}\"\n";
            rules += R"(gk ::= [^:,{}\[\]\U00100000-\U0010FFFF]+ | gs)" "\n";
            rules += "ga ::= \"[\" (gv (\",\" gv)*)? \"]\"\n";
        }
        return any_;
    }

    // The rule for a value of `schema`; `where` names it in errors.
    std::string value(const Json& schema, const std::string& where, int depth = 0) {
        if (depth > 32) throw std::invalid_argument("tools: " + where + ": schema nested too deeply");
        if (schema.is_boolean()) {
            if (!schema.get<bool>()) throw std::invalid_argument("tools: " + where + ": schema false allows no value");
            return any();
        }
        if (!schema.is_object()) return any();
        for (const char* unsupported : {"$ref", "allOf", "not", "if", "patternProperties", "prefixItems"}) {
            if (schema.contains(unsupported))
                throw std::invalid_argument(std::string("tools: ") + where + ": '" + unsupported + "' is not supported");
        }
        if (schema.contains("const")) return add(constant(schema["const"]));
        if (schema.contains("enum")) {
            if (!schema["enum"].is_array() || schema["enum"].empty())
                throw std::invalid_argument("tools: " + where + ": enum must be a non-empty list");
            std::string body;
            for (const auto& v : schema["enum"]) body += (body.empty() ? "" : " | ") + constant(v);
            return add(body);
        }
        for (const char* alternatives : {"anyOf", "oneOf"}) {
            if (!schema.contains(alternatives)) continue;
            if (!schema[alternatives].is_array() || schema[alternatives].empty())
                throw std::invalid_argument(std::string("tools: ") + where + ": " + alternatives + " must be a non-empty list");
            std::string body;
            for (std::size_t i = 0; i < schema[alternatives].size(); ++i)
                body += (body.empty() ? "" : " | ") + value(schema[alternatives][i], where + "." + alternatives, depth + 1);
            return add(body);
        }
        if (schema.contains("type") && schema["type"].is_array()) {
            std::string body;
            for (const auto& t : schema["type"]) {
                auto one = schema;
                one["type"] = t;
                body += (body.empty() ? "" : " | ") + value(one, where, depth + 1);
            }
            if (body.empty()) throw std::invalid_argument("tools: " + where + ": empty type list");
            return add(body);
        }
        std::string type = schema.contains("type") && schema["type"].is_string() ? schema["type"].get<std::string>() : "";
        if (type.empty()) {
            if (schema.contains("properties")) type = "object";
            else if (schema.contains("items")) type = "array";
            else return any();
        }
        if (type == "string") {
            const auto lo = bound(schema, "minLength", 0, where), hi = bound(schema, "maxLength", -1, where);
            std::string chars = kTextChar;
            chars += (lo > 0 || hi >= 0) ? repeat(lo, hi, where) : "*";
            return add("Token(52) " + chars + " Token(52)");
        }
        if (type == "integer") return add(R"("-"? ("0" | [1-9] [0-9]*))");
        if (type == "number") return add(R"("-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+\-]? [0-9]+)?)");
        if (type == "boolean") return add(R"("true" | "false")");
        if (type == "null") return add(R"("null")");
        if (type == "array") {
            const auto item = schema.contains("items") ? value(schema["items"], where + "[]", depth + 1) : any();
            const auto lo = bound(schema, "minItems", 0, where), hi = bound(schema, "maxItems", -1, where);
            repeat(lo, hi, where);   // refuses hi < lo
            if (hi == 0) return add(R"("[" "]")");
            const std::string list = item + " (\",\" " + item + ")" + repeat(std::max<std::int64_t>(0, lo - 1), hi > 0 ? hi - 1 : -1, where);
            return add(lo > 0 ? "\"[\" " + list + " \"]\"" : "\"[\" (" + list + ")? \"]\"");
        }
        if (type == "object") return object(schema, where, depth);
        throw std::invalid_argument("tools: " + where + ": unknown type '" + type + "'");
    }

    std::string object(const Json& schema, const std::string& where, int depth) {
        const bool declared = schema.contains("properties") && schema["properties"].is_object() && !schema["properties"].empty();
        const bool requires_keys = schema.contains("required") && schema["required"].is_array() && !schema["required"].empty();
        if (!declared && !requires_keys) {
            any();
            return "go";
        }
        // Required keys with no declared properties: those keys, any values.
        Json properties = declared ? schema["properties"] : Json::object();
        if (!declared)
            for (const auto& r : schema["required"])
                if (r.is_string()) properties[r.get<std::string>()] = Json::object();
        const auto props = sorted_members(properties);
        std::vector<bool> required(props.size(), false);
        if (schema.contains("required") && schema["required"].is_array()) {
            for (const auto& r : schema["required"]) {
                if (!r.is_string()) continue;
                const auto at = std::find_if(props.begin(), props.end(), [&](const auto& p) { return p.first == r.get<std::string>(); });
                if (at == props.end())
                    throw std::invalid_argument("tools: " + where + ": required key '" + r.get<std::string>() + "' is not a property");
                required[static_cast<std::size_t>(at - props.begin())] = true;
            }
        }
        std::vector<std::string> kv(props.size());
        for (std::size_t i = 0; i < props.size(); ++i)
            kv[i] = literal(props[i].first + ":") + " " + value(*props[i].second, where + "." + props[i].first, depth + 1);
        // rest[i]: keys i.. after a key has been written (each led by a comma);
        // first[i]: keys i.. when none has been written yet.
        const auto n = props.size();
        std::vector<std::string> rest(n + 1), first(n + 1);
        rest[n] = "\"\"";
        first[n] = "\"\"";
        for (std::size_t i = n; i-- > 0;) {
            rest[i] = add(required[i] ? "\",\" " + kv[i] + " " + rest[i + 1]
                                      : "(\",\" " + kv[i] + ")? " + rest[i + 1]);
            first[i] = add(required[i] ? kv[i] + " " + rest[i + 1]
                                       : kv[i] + " " + rest[i + 1] + " | " + first[i + 1]);
        }
        return add("\"{\" " + first[0] + " \"}\"");
    }

private:
    int next_ = 0;
    std::string any_;
};

}  // namespace

GrammarCompiler::GrammarCompiler(const Gemma4Tokenizer& tokenizer) {
    const auto t0 = std::chrono::steady_clock::now();
    auto tokens = std::async(std::launch::async, [&] { return make_compiler(tokenizer, true); });
    text_ = make_compiler(tokenizer, false);
    tokens_ = tokens.get();
    spdlog::info("gemma4 grammar: vocabularies of {} tokens prepared in {:.1f} s", tokenizer.vocab_size(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

Constraint GrammarCompiler::json_object(bool thinking) {
    return json_schema(R"({"type": "object"})", thinking);
}

Constraint GrammarCompiler::json_schema(const std::string& schema, bool thinking) {
    try {
        // Any whitespace between tokens, as vLLM allows (the model pretty-prints
        // JSON), but at most kMaxWhitespace characters in one gap: a model
        // looping on newlines would otherwise run until max_tokens.
        return {text_->CompileJSONSchema(schema, true, std::nullopt, std::nullopt, true, kMaxWhitespace), {kEos, kTurnEnd}, thinking};
    } catch (const std::exception& e) {
        throw std::invalid_argument("response_format: the schema cannot be compiled: " + reason(e));
    }
}

std::string GrammarCompiler::tool_call_ebnf(const Json& tools, ToolChoice choice, const std::string& only) {
    // None: neither a call nor the <|tool_response> that ends a turn of calls.
    if (choice == ToolChoice::None) return "root ::= TokenTagDispatch(excludes=(48, 50))\n";
    if (!tools.is_array() || tools.empty()) throw std::invalid_argument("tools: tool_choice needs a non-empty tools list");
    ToolGrammarWriter w;
    std::string calls;
    for (std::size_t i = 0; i < tools.size(); ++i) {
        const auto& t = tools[i];
        if (!t.is_object() || !t.contains("function") || !t["function"].is_object() || !t["function"].contains("name")
            || !t["function"]["name"].is_string())
            throw std::invalid_argument("tools[" + std::to_string(i) + "]: a function with a name is required");
        const auto name = t["function"]["name"].get<std::string>();
        if (!only.empty() && name != only) continue;
        const auto& f = t["function"];
        const auto args = f.contains("parameters") && !f["parameters"].is_null() ? w.value(f["parameters"], name)
                                                                                 : w.add(R"("{" "}")");
        calls += (calls.empty() ? "" : " | ") + w.add(literal(name) + " " + args);
    }
    if (calls.empty()) throw std::invalid_argument("tool_choice names '" + only + "', which is not in tools");
    auto ebnf = "call ::= \"call:\" (" + calls + ") Token(49)\n" + w.rules;
    if (choice == ToolChoice::Auto)
        return "root ::= TokenTagDispatch((48, call))\n" + ebnf;
    // Required: the thought channel may come first, then at least one call;
    // a named function: exactly one call of it, as OpenAI serves it.
    return std::string("root ::= thought? ") + (only.empty() ? "(Token(48) call)+" : "Token(48) call") + "\n"
           "thought ::= Token(100) ExcludeToken(101)* Token(101)\n" + ebnf;
}

Constraint GrammarCompiler::tool_calls(const Json& tools, ToolChoice choice, const std::string& only) {
    const auto ebnf = tool_call_ebnf(tools, choice, only);
    std::vector<std::int32_t> stops{kEos, kTurnEnd};
    if (choice != ToolChoice::None) stops.push_back(kToolResponse);
    try {
        return {tokens_->CompileGrammar(ebnf), std::move(stops), false};
    } catch (const std::exception& e) {
        spdlog::error("gemma4 grammar: tool grammar did not compile: {}\n{}", reason(e), ebnf);
        throw std::invalid_argument("tools: the tool grammar cannot be compiled: " + reason(e));
    }
}

std::int32_t GrammarCompiler::bitmask_words() {
    return xgrammar::GetBitmaskSize(kVocabSize);
}

}  // namespace foxburrow::gemma4
