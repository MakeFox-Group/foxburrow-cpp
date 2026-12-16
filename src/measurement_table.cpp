#include "foxburrow/measurement_table.hpp"

#include <cuda_runtime_api.h>
#include <spdlog/spdlog.h>

#include <fstream>
#include <mutex>
#include <sstream>
#include <system_error>

namespace foxburrow::measurement_table {
namespace {
// (one writer at a time for every table: appends are a line each, and rare)
std::mutex file_mutex;

void write_line(std::ostream& out, const std::vector<std::string>& fields) {
    for (std::size_t i = 0; i < fields.size(); ++i) out << (i ? "\t" : "") << fields[i];
    out << '\n';
}
}  // namespace

std::vector<std::vector<std::string>> read(const std::filesystem::path& path) {
    std::vector<std::vector<std::string>> lines;
    if (path.empty()) return lines;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::vector<std::string> fields;
        std::string field;
        std::istringstream split(line);
        while (std::getline(split, field, '\t')) fields.push_back(field);
        lines.push_back(std::move(fields));
    }
    return lines;
}

void append(const std::filesystem::path& path, const std::vector<std::string>& fields, std::string_view table) {
    if (path.empty()) return;
    std::lock_guard lock(file_mutex);
    std::ofstream out(path, std::ios::app);
    if (!out) {
        spdlog::warn("[{}] cannot append to {}", table, path.string());
        return;
    }
    write_line(out, fields);
}

bool rewrite(const std::filesystem::path& path, const std::vector<std::vector<std::string>>& lines,
             std::string_view table) {
    if (path.empty()) return false;
    std::lock_guard lock(file_mutex);
    auto part = path;
    part += ".part";
    {
        std::ofstream out(part, std::ios::trunc);
        if (!out) {
            spdlog::warn("[{}] cannot write {}", table, part.string());
            return false;
        }
        for (const auto& fields : lines) write_line(out, fields);
        if (!out.flush()) {
            spdlog::warn("[{}] cannot write {}", table, part.string());
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::rename(part, path, ec);
    if (ec) spdlog::warn("[{}] cannot replace {}: {}", table, path.string(), ec.message());
    return !ec;
}

std::string cuda_versions() {
    int runtime = 0, driver = 0;
    (void)cudaRuntimeGetVersion(&runtime);
    (void)cudaDriverGetVersion(&driver);
    return "rt" + std::to_string(runtime) + " drv" + std::to_string(driver);
}

}  // namespace foxburrow::measurement_table
