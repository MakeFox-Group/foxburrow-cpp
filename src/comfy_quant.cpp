#include "foxburrow/int8_convrot.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <stdexcept>
#include <string>

namespace foxburrow::int8cr {

namespace {

// One integer field, top level first and then params, as ComfyUI reads it.
bool int_field(const nlohmann::json& j, const char* key, int64_t& out, const std::string& who) {
    const nlohmann::json* v = nullptr;
    if (j.contains(key)) v = &j[key];
    else if (j.contains("params") && j["params"].is_object() && j["params"].contains(key)) v = &j["params"][key];
    if (!v) return false;
    if (!v->is_number_integer())
        throw std::runtime_error(who + ".comfy_quant: \"" + key + "\" is not an integer: " + v->dump());
    out = v->get<int64_t>();
    return true;
}

}  // namespace

ComfyQuant parse_comfy_quant(const char* data, std::size_t len, const std::string& who) {
    const std::string text(data, len);
    const auto j = nlohmann::json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (j.is_discarded() || !j.is_object())
        throw std::runtime_error(who + ".comfy_quant is not a JSON object: " + text);
    ComfyQuant q;
    if (j.contains("format")) {
        if (!j["format"].is_string())
            throw std::runtime_error(who + ".comfy_quant: \"format\" is not a string: " + j["format"].dump());
        q.format = j["format"].get<std::string>();
    }
    q.convrot_given = int_field(j, "convrot_groupsize", q.convrot_group, who);
    q.group_given   = int_field(j, "group_size", q.group_size, who);
    return q;
}

int64_t convrot_group_from_json(const char* data, std::size_t len, const std::string& who) {
    try {
        const auto q = parse_comfy_quant(data, len, who);
        if (q.convrot_given && q.convrot_group > 0) return q.convrot_group;
        spdlog::warn("[int8-convrot] {}: no usable convrot_groupsize in comfy_quant; assuming {}",
                     who, kGroupSize);
    } catch (const std::exception& e) {
        spdlog::warn("[int8-convrot] {}; assuming convrot group {}", e.what(), kGroupSize);
    }
    return kGroupSize;
}

}  // namespace foxburrow::int8cr
