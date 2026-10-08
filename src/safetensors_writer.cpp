#include "foxburrow/safetensors_writer.hpp"

#include <spdlog/spdlog.h>

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace foxburrow {

namespace {

// Only the JSON this format actually contains: object, string, array of ints.
// No floats, no nesting beyond two levels, no unicode above ASCII in practice
// (tensor names are module paths). Escaping is still done properly, because a
// tensor name is attacker-adjacent the moment a checkpoint comes from outside.
void json_escape(std::string& out, std::string_view s) {
    out.push_back('"');
    for (const char c : s) {
        switch (c) {
            case '"':  out += "\\\"";  break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[7];
                    std::snprintf(buf, sizeof buf, "\\u%04x",
                                  static_cast<unsigned>(static_cast<unsigned char>(c)));
                    out += buf;
                } else {
                    out.push_back(c);
                }
        }
    }
    out.push_back('"');
}

}  // namespace

std::string torch_dtype_to_safetensors(c10::ScalarType t) {
    switch (t) {
        case c10::kFloat:                   return "F32";
        case c10::kHalf:                    return "F16";
        case c10::kBFloat16:                return "BF16";
        case c10::ScalarType::Float8_e4m3fn: return "F8_E4M3";
        case c10::ScalarType::Float8_e5m2:   return "F8_E5M2";
        case c10::kByte:                    return "U8";
        case c10::kChar:                    return "I8";
        case c10::kShort:                   return "I16";
        case c10::kInt:                     return "I32";
        case c10::kLong:                    return "I64";
        case c10::kBool:                    return "BOOL";
        default:
            throw std::invalid_argument(
                std::string("safetensors has no name for dtype ") +
                c10::toString(t));
    }
}

void safetensors_write(const std::filesystem::path& path,
                       const std::map<std::string, torch::Tensor>& tensors,
                       const std::map<std::string, std::string>& metadata,
                       bool durable) {
    // MATERIALISE FIRST, WRITE SECOND. Every tensor is pulled to contiguous CPU
    // before a byte of the file is opened, because the header has to carry the
    // exact offsets and a .to(kCPU) can throw (an evicted CUDA tensor, a device
    // that fell off the bus). Throwing after the file exists is how you get a
    // valid-looking cache entry over half a model.
    std::vector<std::pair<const std::string*, torch::Tensor>> flat;
    flat.reserve(tensors.size());
    std::size_t blob = 0;
    for (const auto& [name, t] : tensors) {
        if (!t.defined())
            throw std::runtime_error("safetensors_write: undefined tensor '" + name + "'");
        auto host = t.to(torch::kCPU).contiguous();
        blob += static_cast<std::size_t>(host.nbytes());
        flat.emplace_back(&name, std::move(host));
    }

    std::string hdr = "{";
    bool first = true;
    if (!metadata.empty()) {
        hdr += "\"__metadata__\":{";
        bool mf = true;
        for (const auto& [k, v] : metadata) {
            if (!mf) hdr.push_back(',');
            mf = false;
            json_escape(hdr, k);
            hdr.push_back(':');
            json_escape(hdr, v);
        }
        hdr.push_back('}');
        first = false;
    }
    std::size_t off = 0;
    for (const auto& [name, host] : flat) {
        if (!first) hdr.push_back(',');
        first = false;
        json_escape(hdr, *name);
        hdr += ":{\"dtype\":\"";
        hdr += torch_dtype_to_safetensors(host.scalar_type());
        hdr += "\",\"shape\":[";
        for (int64_t i = 0; i < host.dim(); ++i) {
            if (i) hdr.push_back(',');
            hdr += std::to_string(host.size(i));
        }
        const std::size_t n = static_cast<std::size_t>(host.nbytes());
        hdr += "],\"data_offsets\":[";
        hdr += std::to_string(off);
        hdr.push_back(',');
        hdr += std::to_string(off + n);
        hdr += "]}";
        off += n;
    }
    hdr.push_back('}');
    // The reference implementation pads the header to an 8-byte boundary so the
    // blob starts aligned. Trailing spaces are inside the JSON object's closing
    // brace as far as any parser is concerned, so this is just whitespace.
    while ((8 + hdr.size()) % 8 != 0) hdr.push_back(' ');

    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);

    // THE TEMP NAME MUST BE UNIQUE PER WRITER, not per destination.
    //
    // It used to be a flat "<path>.tmp". Two threads writing the same
    // destination -- which happens for real: glucose's 5070 and 5090 are BOTH
    // sm_120, so two cards promoting one checkpoint compute the same fp8 cache
    // key and race -- would then open the SAME inode with O_TRUNC, each writing
    // at its own offset. Worse, once the first rename() publishes that inode as
    // the destination, the loser's still-open fd keeps writing INTO THE
    // PUBLISHED FILE, and its own rename fails with ENOENT and is logged as a
    // harmless warning. The result is a torn cache entry that still carries
    // perfectly valid metadata, so it passes every identity check on load.
    //
    // pid + a process-wide counter makes each writer's scratch its own file, so
    // the rename is a genuine atomic publish and the loser's write is discarded
    // whole instead of landing in the winner's bytes.
    static std::atomic<std::uint64_t> tmp_seq{0};
    const auto tmp = std::filesystem::path(
        path.string() + "." + std::to_string(static_cast<long>(::getpid())) + "."
        + std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed)) + ".tmp");
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("safetensors_write: cannot open " + tmp.string());
        const std::uint64_t n = hdr.size();
        // Little-endian on the wire. Written byte by byte rather than as a raw
        // struct so the file is identical on a big-endian host instead of
        // silently unreadable there.
        unsigned char len[8];
        for (int i = 0; i < 8; ++i) len[i] = static_cast<unsigned char>((n >> (8 * i)) & 0xff);
        f.write(reinterpret_cast<const char*>(len), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        for (const auto& [name, host] : flat) {
            (void)name;
            f.write(reinterpret_cast<const char*>(host.const_data_ptr()),
                    static_cast<std::streamsize>(host.nbytes()));
            if (!f) throw std::runtime_error("safetensors_write: short write to " + tmp.string());
        }
        f.flush();
        if (!f) throw std::runtime_error("safetensors_write: flush failed on " + tmp.string());
    }
    // Forced to disk through a descriptor of its own (the stream has none to
    // offer): the file's bytes before the rename, the directory's entry after.
    const auto sync_path = [](const std::filesystem::path& what, int flags) {
        const int fd = ::open(what.c_str(), flags | O_CLOEXEC);
        if (fd < 0) return false;
        const bool synced = ::fsync(fd) == 0;
        ::close(fd);
        return synced;
    };
    if (durable && !sync_path(tmp, O_RDONLY)) {
        std::filesystem::remove(tmp, ec);
        throw std::runtime_error("safetensors_write: could not force " + tmp.string() + " to disk");
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        throw std::runtime_error("safetensors_write: rename failed: " + ec.message());
    }
    if (durable && !sync_path(path.parent_path(), O_RDONLY | O_DIRECTORY))
        throw std::runtime_error("safetensors_write: could not force the directory of " + path.string() + " to disk");
    spdlog::info("[st-write] {} — {} tensors, {} MiB",
                 path.filename().string(), flat.size(), blob >> 20);
}

}  // namespace foxburrow
