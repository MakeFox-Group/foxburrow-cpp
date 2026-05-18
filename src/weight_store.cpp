#include "foxburrow/weight_store.hpp"

namespace foxburrow {

std::shared_ptr<SafetensorsFile> WeightStore::open(const std::filesystem::path& path) {
    const auto key = std::filesystem::weakly_canonical(path).string();
    {
        std::shared_lock lock(mu_);
        auto it = files_.find(key);
        if (it != files_.end()) return it->second;
    }
    std::unique_lock lock(mu_);
    auto it = files_.find(key);
    if (it != files_.end()) return it->second;
    auto file = SafetensorsFile::open(path);
    files_.emplace(key, file);
    return file;
}

std::shared_ptr<SafetensorsFile> WeightStore::get(const std::filesystem::path& path) const {
    const auto key = std::filesystem::weakly_canonical(path).string();
    std::shared_lock lock(mu_);
    auto it = files_.find(key);
    if (it == files_.end()) return {};
    return it->second;
}

void WeightStore::release(const std::filesystem::path& path) {
    const auto key = std::filesystem::weakly_canonical(path).string();
    std::unique_lock lock(mu_);
    files_.erase(key);
}

std::size_t WeightStore::size() const {
    std::shared_lock lock(mu_);
    return files_.size();
}

}  // namespace foxburrow
