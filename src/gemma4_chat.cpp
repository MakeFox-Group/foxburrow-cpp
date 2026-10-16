#include "foxburrow/gemma4_chat.hpp"

#include "foxburrow/gemma4_tokenizer.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace foxburrow {

namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view kQ = "<|\"|>";   // Gemma's string delimiter token text

// ---- Python value semantics -------------------------------------------------

bool truthy(const Json& v) {
    switch (v.type()) {
        case Json::value_t::null:            return false;
        case Json::value_t::boolean:         return v.get<bool>();
        case Json::value_t::number_integer:  return v.get<std::int64_t>() != 0;
        case Json::value_t::number_unsigned: return v.get<std::uint64_t>() != 0;
        case Json::value_t::number_float:    return v.get<double>() != 0.0;
        case Json::value_t::string:          return !v.get_ref<const std::string&>().empty();
        case Json::value_t::array:
        case Json::value_t::object:          return !v.empty();
        default:                             return false;
    }
}

bool has(const Json& v, std::string_view key) {
    return v.is_object() && v.contains(key);
}

// `x is iterable and x is not string`: lists, and mappings (which iterate
// their keys).
bool iterable_not_string(const Json& v) { return v.is_array() || v.is_object(); }

// The elements a Jinja `for` over `v` visits: a list's items, a mapping's
// keys, a string's characters.
std::vector<Json> iterate(const Json& v) {
    std::vector<Json> out;
    if (v.is_array()) {
        for (const auto& item : v) out.push_back(item);
    } else if (v.is_object()) {
        for (auto it = v.begin(); it != v.end(); ++it) out.emplace_back(it.key());
    } else if (v.is_string()) {
        const auto& s = v.get_ref<const std::string&>();
        for (std::size_t i = 0; i < s.size();) {
            std::size_t n = 1;
            const auto lead = static_cast<unsigned char>(s[i]);
            if (lead >= 0xF0) n = 4; else if (lead >= 0xE0) n = 3; else if (lead >= 0xC0) n = 2;
            n = std::min(n, s.size() - i);
            out.emplace_back(s.substr(i, n));
            i += n;
        }
    } else {
        throw std::invalid_argument("chat template: value is not iterable");
    }
    return out;
}

// Python `needle in haystack` for a list or mapping haystack.
bool contains(const Json& haystack, std::string_view needle) {
    if (haystack.is_object()) return haystack.contains(needle);
    if (haystack.is_array()) {
        for (const auto& item : haystack)
            if (item.is_string() && item.get_ref<const std::string&>() == needle) return true;
    }
    return false;
}

// ASCII case mapping. Python maps all of Unicode; tool schemas and their type
// names are ASCII, and the parity corpus is what proves the shapes in use.
std::string ascii_lower(std::string s) {
    for (auto& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}
std::string ascii_upper(std::string s) {
    for (auto& c : s) if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    return s;
}

// Jinja `dictsort`: by key, case-insensitively, stable (equal keys keep their
// insertion order, as Python's sort does).
std::vector<std::pair<std::string, const Json*>> dictsort(const Json& mapping) {
    if (!mapping.is_object()) throw std::invalid_argument("chat template: dictsort of a non-mapping");
    std::vector<std::pair<std::string, const Json*>> items;
    for (auto it = mapping.begin(); it != mapping.end(); ++it) items.emplace_back(it.key(), &it.value());
    std::stable_sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        return ascii_lower(a.first) < ascii_lower(b.first);
    });
    return items;
}

// Python's repr(float): the shortest round-trip digits, positional when the
// decimal exponent lies in [-4, 16), scientific otherwise, and always a
// decimal point or an exponent.
std::string python_float(double x) {
    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x < 0 ? "-inf" : "inf";
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof buf, x, std::chars_format::scientific);
    std::string sci(buf, res.ptr);
    std::string sign;
    if (!sci.empty() && sci[0] == '-') { sign = "-"; sci.erase(0, 1); }
    const auto e = sci.find('e');
    std::string mantissa = sci.substr(0, e);
    const int exponent = std::stoi(sci.substr(e + 1));
    std::string digits;
    for (const char c : mantissa) if (c != '.') digits += c;
    const int decpt = exponent + 1;   // value = 0.DIGITS x 10^decpt
    std::string out;
    if (decpt <= -4 || decpt > 16) {
        out = digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        char ebuf[16];
        std::snprintf(ebuf, sizeof ebuf, "e%c%02d", exponent < 0 ? '-' : '+', std::abs(exponent));
        out += ebuf;
    } else if (decpt <= 0) {
        out = "0." + std::string(static_cast<std::size_t>(-decpt), '0') + digits;
    } else if (static_cast<std::size_t>(decpt) >= digits.size()) {
        out = digits + std::string(static_cast<std::size_t>(decpt) - digits.size(), '0') + ".0";
    } else {
        out = digits.substr(0, static_cast<std::size_t>(decpt)) + "." + digits.substr(static_cast<std::size_t>(decpt));
    }
    return sign + out;
}

// Python's repr(str), as it appears inside a printed list or dict.
std::string python_repr_string(const std::string& s) {
    const bool has_single = s.find('\'') != std::string::npos;
    const bool has_double = s.find('"') != std::string::npos;
    const char quote = has_single && !has_double ? '"' : '\'';
    std::string out(1, quote);
    for (const unsigned char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == static_cast<unsigned char>(quote)) { out += '\\'; out += static_cast<char>(c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20 || c == 0x7F) {
            char hex[8];
            std::snprintf(hex, sizeof hex, "\\x%02x", c);
            out += hex;
        } else {
            out += static_cast<char>(c);
        }
    }
    out += quote;
    return out;
}

std::string python_repr(const Json& v) {
    if (v.is_string()) return python_repr_string(v.get_ref<const std::string&>());
    if (v.is_array()) {
        std::string out = "[";
        bool first = true;
        for (const auto& item : v) {
            if (!first) out += ", ";
            first = false;
            out += python_repr(item);
        }
        return out + "]";
    }
    if (v.is_object()) {
        std::string out = "{";
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            out += python_repr_string(it.key()) + ": " + python_repr(it.value());
        }
        return out + "}";
    }
    return python_str(v);
}

std::size_t utf8_char_at(const std::string& s, std::size_t pos, std::uint32_t& cp) {
    const auto lead = static_cast<unsigned char>(s[pos]);
    std::size_t n = lead < 0x80 ? 1 : lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    if (pos + n > s.size()) n = 1;
    cp = n == 1 ? lead : n == 2 ? (lead & 0x1F) : n == 3 ? (lead & 0x0F) : (lead & 0x07);
    for (std::size_t k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[pos + k]) & 0x3F);
    return n;
}

// str.isspace() for one code point.
bool python_space(std::uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0
        || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029
        || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

std::string text_of(const Json& v) { return v.is_string() ? v.get<std::string>() : python_str(v); }

// ---- The template's macros --------------------------------------------------

std::string format_argument(const Json& argument, bool escape_keys = true) {
    if (argument.is_null()) return "null";
    if (argument.is_string()) return std::string(kQ) + argument.get<std::string>() + std::string(kQ);
    if (argument.is_boolean()) return argument.get<bool>() ? "true" : "false";
    if (argument.is_object()) {
        std::string out = "{";
        bool first = true;
        for (const auto& [key, value] : dictsort(argument)) {
            if (!first) out += ",";
            first = false;
            out += escape_keys ? std::string(kQ) + key + std::string(kQ) : key;
            out += ":" + format_argument(*value, escape_keys);
        }
        return out + "}";
    }
    if (argument.is_array()) {
        std::string out = "[";
        for (std::size_t i = 0; i < argument.size(); ++i) {
            out += format_argument(argument[i], escape_keys);
            if (i + 1 < argument.size()) out += ",";
        }
        return out + "]";
    }
    return python_str(argument);
}

std::string format_type_argument(const Json& type_value) {
    if (type_value.is_null()) return std::string(kQ) + "OBJECT" + std::string(kQ);
    if (type_value.is_string()) return std::string(kQ) + ascii_upper(type_value.get<std::string>()) + std::string(kQ);
    if (iterable_not_string(type_value)) {
        const auto items = iterate(type_value);
        std::string out = "[";
        for (std::size_t i = 0; i < items.size(); ++i) {
            if (items[i].is_string()) out += std::string(kQ) + ascii_upper(items[i].get<std::string>()) + std::string(kQ);
            else out += format_argument(items[i]);
            if (i + 1 < items.size()) out += ",";
        }
        return out + "]";
    }
    return format_argument(type_value);
}

std::string quoted_list(const Json& list) {
    const auto items = iterate(list);
    std::string out;
    for (std::size_t i = 0; i < items.size(); ++i) {
        out += std::string(kQ) + text_of(items[i]) + std::string(kQ);
        if (i + 1 < items.size()) out += ",";
    }
    return out;
}

std::string format_parameters(const Json& properties, bool filter_keys = false) {
    static const std::vector<std::string> standard_keys = {"description", "type", "properties", "required", "nullable"};
    std::string out;
    bool found_first = false;
    for (const auto& [key, value_ptr] : dictsort(properties)) {
        const Json& value = *value_ptr;
        if (filter_keys && std::find(standard_keys.begin(), standard_keys.end(), key) != standard_keys.end()) continue;
        if (found_first) out += ",";
        found_first = true;
        out += key + ":{";
        bool add_comma = false;
        auto comma = [&] {
            if (add_comma) out += ",";
            else add_comma = true;
        };
        if (value.is_object()) {
            const Json vtype = has(value, "type") && truthy(value["type"]) ? value["type"] : Json();
            auto is_type = [&](const char* lower, const char* upper) {
                return (vtype.is_string() && ascii_upper(vtype.get<std::string>()) == upper)
                    || (iterable_not_string(vtype) && (contains(vtype, lower) || contains(vtype, upper)));
            };
            const bool is_string_type = is_type("string", "STRING");
            const bool is_array_type = is_type("array", "ARRAY");
            const bool is_object_type = is_type("object", "OBJECT");
            if (has(value, "description") && truthy(value["description"])) {
                out += "description:" + std::string(kQ) + text_of(value["description"]) + std::string(kQ);
                add_comma = true;
            }
            if (is_string_type) {
                if (has(value, "enum") && truthy(value["enum"])) {
                    comma();
                    out += "enum:" + format_argument(value["enum"]);
                }
            } else if (is_array_type) {
                if (has(value, "items") && value["items"].is_object() && truthy(value["items"])) {
                    comma();
                    out += "items:{";
                    bool items_first = false;
                    for (const auto& [item_key, item_value_ptr] : dictsort(value["items"])) {
                        const Json& item_value = *item_value_ptr;
                        if (item_value.is_null()) continue;
                        if (items_first) out += ",";
                        items_first = true;
                        if (item_key == "properties") {
                            out += "properties:{";
                            if (item_value.is_object()) out += format_parameters(item_value);
                            out += "}";
                        } else if (item_key == "required") {
                            out += "required:[" + quoted_list(item_value) + "]";
                        } else if (item_key == "type") {
                            out += "type:" + format_type_argument(item_value);
                        } else {
                            out += item_key + ":" + format_argument(item_value);
                        }
                    }
                    out += "}";
                }
            }
            if (has(value, "nullable") && truthy(value["nullable"])) {
                comma();
                out += "nullable:true";
            }
            const bool has_properties = has(value, "properties") && value["properties"].is_object();
            if (is_object_type || has_properties) {
                comma();
                out += "properties:{";
                out += has_properties ? format_parameters(value["properties"]) : format_parameters(value, true);
                out += "}";
                if (has(value, "required") && truthy(value["required"])) {
                    comma();
                    out += "required:[" + quoted_list(value["required"]) + "]";
                }
            }
            comma();
            out += "type:" + format_type_argument(truthy(vtype) ? vtype : Json("object"));
        } else {
            out += "type:" + format_type_argument(Json("object"));
        }
        out += "}";
    }
    return out;
}

std::string format_function_declaration(const Json& tool) {
    const Json& fn = has(tool, "function") ? tool["function"] : tool;
    const std::string name = has(fn, "name") && truthy(fn["name"]) ? text_of(fn["name"]) : "unknown";
    const std::string description = has(fn, "description") && truthy(fn["description"]) ? text_of(fn["description"]) : "";
    std::string out = "declaration:" + name + "{description:" + std::string(kQ) + description + std::string(kQ);
    const Json* params = nullptr;
    for (const char* key : {"parameters", "input_schema", "inputSchema"}) {
        if (has(fn, key) && truthy(fn[key])) { params = &fn[key]; break; }
    }
    if (params && params->is_object()) {
        const Json& p = *params;
        out += ",parameters:{";
        if (has(p, "properties") && truthy(p["properties"]))
            out += "properties:{" + format_parameters(p["properties"]) + "},";
        if (has(p, "required") && truthy(p["required"]))
            out += "required:[" + quoted_list(p["required"]) + "],";
        out += "type:" + format_type_argument(has(p, "type") && truthy(p["type"]) ? p["type"] : Json("object")) + "}";
    }
    if (has(fn, "response") && fn["response"].is_object()) {
        const Json& r = fn["response"];
        out += ",response:{";
        if (has(r, "description") && truthy(r["description"]))
            out += "description:" + std::string(kQ) + text_of(r["description"]) + std::string(kQ) + ",";
        out += "type:" + format_type_argument(has(r, "type") && truthy(r["type"]) ? r["type"] : Json("object")) + "}";
    }
    return out + "}";
}

std::string format_tool_response_block(const std::string& tool_name, const Json& response) {
    std::string out = "<|tool_response>";
    if (response.is_object()) {
        out += "response:" + tool_name + "{";
        const auto items = dictsort(response);
        for (std::size_t i = 0; i < items.size(); ++i) {
            out += items[i].first + ":" + format_argument(*items[i].second, false);
            if (i + 1 < items.size()) out += ",";
        }
        out += "}";
    } else {
        out += "response:" + tool_name + "{value:" + format_argument(response, false) + "}";
    }
    return out + "<tool_response|>";
}

const char* media_placeholder(const Json& part) {
    if (!part.is_object() || !part.contains("type")) return nullptr;
    const auto& type = part["type"];
    if (type == "image" || type == "image_url") return "<|image|>";
    if (type == "audio" || type == "input_audio") return "<|audio|>";
    if (type == "video") return "<|video|>";
    return nullptr;
}

std::string role_of(const Json& message) {
    if (!has(message, "role") || !message["role"].is_string())
        throw std::invalid_argument("chat message without a role");
    return message["role"].get<std::string>();
}

}  // namespace

std::string python_str(const nlohmann::ordered_json& value) {
    switch (value.type()) {
        case Json::value_t::null:            return "None";
        case Json::value_t::boolean:         return value.get<bool>() ? "True" : "False";
        case Json::value_t::number_integer:  return std::to_string(value.get<std::int64_t>());
        case Json::value_t::number_unsigned: return std::to_string(value.get<std::uint64_t>());
        case Json::value_t::number_float:    return python_float(value.get<double>());
        case Json::value_t::string:          return value.get<std::string>();
        default:                             return python_repr(value);
    }
}

std::string python_strip(const std::string& s) {
    std::size_t begin = 0, end = s.size();
    while (begin < end) {
        std::uint32_t cp;
        const std::size_t n = utf8_char_at(s, begin, cp);
        if (!python_space(cp)) break;
        begin += n;
    }
    while (end > begin) {
        std::size_t start = end - 1;
        while (start > begin && (static_cast<unsigned char>(s[start]) & 0xC0) == 0x80) --start;
        std::uint32_t cp;
        utf8_char_at(s, start, cp);
        if (!python_space(cp)) break;
        end = start;
    }
    return s.substr(begin, end - begin);
}

nlohmann::ordered_json normalize_chat_messages(const nlohmann::ordered_json& messages) {
    if (!messages.is_array()) throw std::invalid_argument("messages must be an array");
    if (messages.empty()) throw std::invalid_argument("Cannot apply chat template to an empty conversation");
    Json out = Json::array();
    for (const auto& message : messages) {
        if (!message.is_object()) throw std::invalid_argument("each message must be an object");
        const std::string role = role_of(message);
        Json parts = Json::array();
        const Json content = message.contains("content") ? message["content"] : Json();
        auto add_text = [&](const Json& text) {
            if (!text.is_string()) throw std::invalid_argument("text content must be a string");
            parts.push_back({{"type", "text"}, {"text", text}});
        };
        if (content.is_string()) {
            add_text(content);
        } else if (content.is_array()) {
            for (const auto& part : content) {
                if (part.is_string()) { add_text(part); continue; }
                if (!part.is_object() || !part.contains("type") || !part["type"].is_string())
                    throw std::invalid_argument("content part without a type");
                const auto type = part["type"].get<std::string>();
                if (type == "text" || type == "input_text" || type == "output_text") {
                    if (part.contains("text") && !part["text"].is_null()) add_text(part["text"]);
                } else if (type == "refusal") {
                    if (part.contains("refusal") && !part["refusal"].is_null()) add_text(part["refusal"]);
                } else if (type == "image_url" || type == "input_image" || type == "image_embeds") {
                    parts.push_back({{"type", "image"}});
                } else {
                    throw std::invalid_argument("unsupported content part type: " + type);
                }
            }
        } else if (!content.is_null()) {
            throw std::invalid_argument("message content must be a string, an array or null");
        }

        Json result = {{"role", role}, {"content", parts}};
        if (role == "assistant") {
            if (message.contains("tool_calls") && !message["tool_calls"].is_null()) {
                const auto& calls = message["tool_calls"];
                if (!calls.is_array()) throw std::invalid_argument("tool_calls must be an array");
                if (!calls.empty()) {
                    Json normalized = Json::array();
                    for (const auto& call : calls) {
                        if (!call.is_object()) throw std::invalid_argument("assistant tool_calls entries must be objects");
                        if (call.value("type", std::string("function")) != "function"
                            || !call.contains("function") || !call["function"].is_object())
                            throw std::invalid_argument("only function tool calls are supported");
                        Json c = call;
                        Json& function = c["function"];
                        Json parsed = Json::object();
                        if (function.contains("arguments") && truthy(function["arguments"])) {
                            const auto& arguments = function["arguments"];
                            if (arguments.is_object()) {
                                parsed = arguments;
                            } else if (arguments.is_string()) {
                                // As the reference: malformed or non-object
                                // arguments in history become an empty object
                                // rather than failing every later turn.
                                const auto decoded = Json::parse(arguments.get<std::string>(), nullptr, false);
                                if (decoded.is_object()) parsed = decoded;
                            }
                        }
                        function["arguments"] = parsed;
                        normalized.push_back(std::move(c));
                    }
                    result["tool_calls"] = std::move(normalized);
                }
            }
            std::string reasoning;
            if (message.contains("reasoning") && message["reasoning"].is_string()) {
                reasoning = message["reasoning"].get<std::string>();
            } else if (message.contains("reasoning_content") && message["reasoning_content"].is_string()) {
                reasoning = message["reasoning_content"].get<std::string>();
            } else if (message.contains("reasoning_details") && message["reasoning_details"].is_array()) {
                for (const auto& detail : message["reasoning_details"]) {
                    if (detail.is_object() && detail.contains("text") && detail["text"].is_string())
                        reasoning += detail["text"].get<std::string>();
                }
            }
            if (!reasoning.empty()) {
                result["reasoning"] = reasoning;
                result["reasoning_content"] = reasoning;
            }
        } else if (role == "tool") {
            if (message.contains("tool_call_id")) result["tool_call_id"] = message["tool_call_id"];
            bool all_text = true;
            for (const auto& part : parts) all_text = all_text && part["type"] == "text";
            if (all_text) {
                std::string joined;
                for (std::size_t i = 0; i < parts.size(); ++i) {
                    if (i) joined += "\n";
                    joined += parts[i]["text"].get<std::string>();
                }
                result["content"] = joined;
            }
        }
        if (message.contains("name") && message["name"].is_string()) result["name"] = message["name"];
        out.push_back(std::move(result));
    }
    return out;
}

std::string render_chat_prompt(const nlohmann::ordered_json& messages,
                               const nlohmann::ordered_json& tools,
                               const Gemma4ChatOptions& options) {
    if (!messages.is_array()) throw std::invalid_argument("messages must be an array");
    std::string out = "<bos>";
    std::string prev_message_type;       // "" is the template's None
    std::string prev_non_tool_role;
    std::size_t first = 0;

    const bool first_is_system = !messages.empty()
        && (role_of(messages[0]) == "system" || role_of(messages[0]) == "developer");
    const bool have_tools = truthy(tools);
    if (options.enable_thinking || have_tools || first_is_system) {
        out += "<|turn>system\n";
        if (options.enable_thinking) {
            out += "<|think|>\n";
            prev_message_type = "think";
        }
        if (first_is_system) {
            const Json content = messages[0].contains("content") ? messages[0]["content"] : Json();
            if (content.is_string()) {
                out += python_strip(content.get<std::string>());
            } else if (iterable_not_string(content)) {
                for (const auto& item : iterate(content)) {
                    if (item.is_object() && item.contains("text")) out += python_strip(text_of(item["text"])) + " ";
                }
            }
            first = 1;
        }
        if (have_tools) {
            for (const auto& tool : iterate(tools)) out += "<|tool>" + python_strip(format_function_declaration(tool)) + "<tool|>";
            prev_message_type = "tool";
        }
        out += "<turn|>\n";
    }

    const std::size_t count = messages.size();
    std::ptrdiff_t last_user = -1;
    for (std::size_t i = first; i < count; ++i)
        if (role_of(messages[i]) == "user") last_user = static_cast<std::ptrdiff_t>(i - first);

    for (std::size_t i = first; i < count; ++i) {
        const Json& message = messages[i];
        const std::string raw_role = role_of(message);
        if (raw_role == "tool") continue;
        const std::size_t index0 = i - first;
        prev_message_type.clear();
        const std::string role = raw_role == "assistant" ? "model" : raw_role;
        const bool has_tool_calls = has(message, "tool_calls") && truthy(message["tool_calls"]);
        if (!(role == "model" && prev_non_tool_role == "assistant")) out += "<|turn>" + role + "\n";

        std::string thinking;
        if (has(message, "reasoning") && truthy(message["reasoning"])) thinking = text_of(message["reasoning"]);
        else if (has(message, "reasoning_content") && truthy(message["reasoning_content"])) thinking = text_of(message["reasoning_content"]);
        const bool thinking_gate = static_cast<std::ptrdiff_t>(index0) > last_user || options.preserve_thinking;
        if (!thinking.empty() && thinking_gate && has_tool_calls)
            out += "<|channel>thought\n" + thinking + "\n<channel|>";

        if (has_tool_calls) {
            for (const auto& call : iterate(message["tool_calls"])) {
                const Json& function = has(call, "function") ? call["function"] : call;
                const std::string name = has(function, "name") && truthy(function["name"]) ? text_of(function["name"]) : "unknown";
                out += "<|tool_call>call:" + name + "{";
                if (has(function, "arguments")) {
                    const Json& arguments = function["arguments"];
                    if (arguments.is_object()) {
                        bool args_first = false;
                        for (const auto& [key, value] : dictsort(arguments)) {
                            if (args_first) out += ",";
                            args_first = true;
                            out += key + ":" + format_argument(*value, false);
                        }
                    } else if (arguments.is_string()) {
                        out += arguments.get<std::string>();
                    } else if (!arguments.is_null()) {
                        out += format_argument(arguments, false);
                    }
                }
                out += "}<tool_call|>";
            }
            prev_message_type = "tool_call";
        }

        bool responses_out = false;
        if (has(message, "tool_responses") && truthy(message["tool_responses"])) {
            for (const auto& response : iterate(message["tool_responses"])) {
                const std::string name = has(response, "name") && truthy(response["name"]) ? text_of(response["name"]) : "unknown";
                const Json body = has(response, "response") ? response["response"] : Json("");
                out += format_tool_response_block(name, body);
                responses_out = true;
                prev_message_type = "tool_response";
            }
        } else if (has_tool_calls) {
            for (std::size_t k = i + 1; k < count && role_of(messages[k]) == "tool"; ++k) {
                const Json& follow = messages[k];
                std::string name = has(follow, "name") && truthy(follow["name"]) ? text_of(follow["name"]) : "unknown";
                for (const auto& call : iterate(message["tool_calls"])) {
                    if (!(has(call, "id") && has(follow, "tool_call_id") && call["id"] == follow["tool_call_id"])) continue;
                    if (has(call, "function") && has(call["function"], "name") && truthy(call["function"]["name"]))
                        name = text_of(call["function"]["name"]);
                    else if (has(call, "name") && truthy(call["name"]))
                        name = text_of(call["name"]);
                }
                const Json body = has(follow, "content") ? follow["content"] : Json("");
                if (body.is_array()) {
                    std::string text;
                    for (const auto& part : body) {
                        if (part.is_object() && part.contains("type") && part["type"] == "text" && part.contains("text"))
                            text += text_of(part["text"]);
                    }
                    out += format_tool_response_block(name, Json(text));
                    for (const auto& part : body) {
                        if (const char* placeholder = media_placeholder(part)) out += placeholder;
                    }
                } else {
                    out += format_tool_response_block(name, body);
                }
                responses_out = true;
                prev_message_type = "tool_response";
            }
        }

        std::string captured;
        const Json content = has(message, "content") ? message["content"] : Json();
        if (content.is_string()) {
            captured = python_strip(content.get<std::string>());
        } else if (iterable_not_string(content)) {
            for (const auto& item : iterate(content)) {
                if (item.is_object() && item.contains("type") && item["type"] == "text" && item.contains("text"))
                    captured += python_strip(text_of(item["text"]));
                else if (const char* placeholder = media_placeholder(item))
                    captured += placeholder;
            }
        }
        out += captured;
        const bool has_content = !python_strip(captured).empty();

        std::string next_role;
        for (std::size_t j = i + 1; j < count; ++j) {
            const std::string r = role_of(messages[j]);
            if (r != "tool") { next_role = r; break; }
        }
        const bool continues_into_next = role == "model" && next_role == "assistant" && !has_tool_calls && !responses_out;
        if (prev_message_type == "tool_call" && !responses_out) out += "<|tool_response>";
        else if (continues_into_next) out += "\n";
        else if (!(responses_out && !has_content)) out += "<turn|>\n";
        prev_non_tool_role = raw_role;
    }

    if (options.add_generation_prompt) {
        if (prev_message_type != "tool_response" && prev_message_type != "tool_call") out += "<|turn>model\n";
        if (!options.enable_thinking && prev_message_type != "tool_call") out += "<|channel>thought\n<channel|>";
    }
    return out;
}

// ---- Gemma value syntax ------------------------------------------------------

namespace {

void skip_space(std::string_view t, std::size_t& p) {
    while (p < t.size() && (t[p] == ' ' || t[p] == '\n' || t[p] == '\t' || t[p] == '\r')) ++p;
}

[[noreturn]] void bad_value(std::string_view why, std::size_t p) {
    throw std::invalid_argument("malformed tool-call value at " + std::to_string(p) + ": " + std::string(why));
}

std::string gemma_string(std::string_view t, std::size_t& p) {
    if (t.substr(p, kQ.size()) != kQ) bad_value("expected a string", p);
    const auto start = p + kQ.size();
    const auto end = t.find(kQ, start);
    if (end == std::string_view::npos) bad_value("unterminated string", p);
    p = end + kQ.size();
    return std::string(t.substr(start, end - start));
}

}  // namespace

nlohmann::ordered_json parse_gemma_value(std::string_view t, std::size_t& p) {
    skip_space(t, p);
    if (p >= t.size()) bad_value("missing value", p);
    if (t.substr(p, kQ.size()) == kQ) return gemma_string(t, p);
    if (t[p] == '{') {
        ++p;
        Json object = Json::object();
        skip_space(t, p);
        if (p < t.size() && t[p] == '}') { ++p; return object; }
        for (;;) {
            skip_space(t, p);
            std::string key;
            if (t.substr(p, kQ.size()) == kQ) {
                key = gemma_string(t, p);
            } else {
                const auto colon = t.find(':', p);
                if (colon == std::string_view::npos) bad_value("key without ':'", p);
                key = python_strip(std::string(t.substr(p, colon - p)));
                p = colon;
            }
            skip_space(t, p);
            if (p >= t.size() || t[p] != ':') bad_value("expected ':'", p);
            ++p;
            object[key] = parse_gemma_value(t, p);
            skip_space(t, p);
            if (p < t.size() && t[p] == ',') { ++p; continue; }
            if (p < t.size() && t[p] == '}') { ++p; return object; }
            bad_value("expected ',' or '}'", p);
        }
    }
    if (t[p] == '[') {
        ++p;
        Json array = Json::array();
        skip_space(t, p);
        if (p < t.size() && t[p] == ']') { ++p; return array; }
        for (;;) {
            array.push_back(parse_gemma_value(t, p));
            skip_space(t, p);
            if (p < t.size() && t[p] == ',') { ++p; continue; }
            if (p < t.size() && t[p] == ']') { ++p; return array; }
            bad_value("expected ',' or ']'", p);
        }
    }
    for (const auto& [word, value] : {std::pair<std::string_view, Json>{"true", true}, {"false", false}, {"null", nullptr}}) {
        if (t.substr(p, word.size()) == word) { p += word.size(); return value; }
    }
    // A number, as Python prints it (also 1e+16, inf, nan).
    std::size_t end = p;
    while (end < t.size() && std::string_view("+-0123456789.eEinfa").find(t[end]) != std::string_view::npos) ++end;
    if (end == p) bad_value("unexpected character", p);
    const std::string number(t.substr(p, end - p));
    const auto parsed = Json::parse(number, nullptr, false);
    p = end;
    if (parsed.is_number()) return parsed;
    if (number == "inf" || number == "-inf" || number == "nan") return number;   // JSON has no such numbers
    bad_value("not a number: " + number, p);
}

// ---- Output parser -----------------------------------------------------------

struct Gemma4OutputParser::State {
    enum class Mode { Content, Reasoning, ToolCall };
    const Gemma4Tokenizer& tok;
    Mode mode = Mode::Content;
    Gemma4Tokenizer::StreamDecoder decoder;
    std::string call;                  // the open tool call's text
    bool in_head = false;              // the channel's opening "thought\n" not yet passed
    std::string head;

    explicit State(const Gemma4Tokenizer& t) : tok(t), decoder(t, false) {}

    void route(const std::string& text, Delta& d) {
        if (text.empty()) return;
        switch (mode) {
            case Mode::Content: d.content += text; break;
            case Mode::ToolCall: call += text; break;
            case Mode::Reasoning: {
                if (!in_head) {
                    d.reasoning += text;
                    break;
                }
                // The channel opens with its name and a newline, "thought\n",
                // which is the channel's header, not reasoning.
                static constexpr std::string_view kHead = "thought\n";
                head += text;
                const auto n = std::min(head.size(), kHead.size());
                if (std::string_view(head).substr(0, n) != kHead.substr(0, n)) {
                    d.reasoning += head;   // no header after all
                } else if (head.size() >= kHead.size()) {
                    d.reasoning += head.substr(kHead.size());
                } else {
                    break;                 // still a prefix of the header
                }
                head.clear();
                in_head = false;
                break;
            }
        }
    }
    void flush(Delta& d) {
        route(decoder.finish(), d);
        // A channel that closed inside its header ("thought" alone) had no reasoning.
        head.clear();
        in_head = false;
    }
    void close_call(Delta& d) {
        // "call:NAME{...}"
        const auto brace = call.find('{');
        if (call.rfind("call:", 0) == 0 && brace != std::string::npos) {
            try {
                std::size_t p = brace;
                Gemma4ToolCall c;
                c.name = python_strip(call.substr(5, brace - 5));
                c.arguments = parse_gemma_value(call, p);
                if (c.arguments.is_object() && !c.name.empty()) {
                    d.calls.push_back(std::move(c));
                    call.clear();
                    return;
                }
            } catch (const std::invalid_argument&) {
            }
        }
        // Malformed: keep the text rather than lose it.
        d.content += "<|tool_call>" + call + "<tool_call|>";
        call.clear();
    }
};

Gemma4OutputParser::Gemma4OutputParser(const Gemma4Tokenizer& tokenizer)
    : state_(std::make_unique<State>(tokenizer)) {}

Gemma4OutputParser::~Gemma4OutputParser() = default;

Gemma4OutputParser::Delta Gemma4OutputParser::push(std::int32_t id) {
    auto& s = *state_;
    Delta d;
    using Mode = State::Mode;
    switch (id) {
        case gemma4::kChannel:
            s.flush(d);
            s.mode = Mode::Reasoning;
            s.in_head = true;
            return d;
        case gemma4::kChannelEnd:
            s.flush(d);
            s.mode = Mode::Content;
            return d;
        case gemma4::kToolCall:
            s.flush(d);
            s.mode = Mode::ToolCall;
            s.call.clear();
            return d;
        case gemma4::kToolCallEnd:
            s.flush(d);
            s.close_call(d);
            s.mode = Mode::Content;
            return d;
        case gemma4::kQuote:
            if (s.mode == Mode::ToolCall) {
                s.flush(d);
                s.call += kQ;
                return d;
            }
            break;
        default:
            break;
    }
    s.route(s.decoder.push(id), d);
    return d;
}

Gemma4OutputParser::Delta Gemma4OutputParser::finish() {
    auto& s = *state_;
    Delta d;
    s.flush(d);
    if (s.mode == State::Mode::ToolCall) {
        d.content += "<|tool_call>" + s.call;
        s.call.clear();
    }
    s.mode = State::Mode::Content;
    return d;
}

}  // namespace foxburrow
