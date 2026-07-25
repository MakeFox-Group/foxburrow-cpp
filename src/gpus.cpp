#include "foxburrow/gpus.hpp"

#include "foxburrow/event_bus.hpp"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <cstdio>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace foxburrow {

namespace {

std::string uuid_to_canonical(const cudaUUID_t& u) {
    // Bytes are little-endian-grouped per CUDA convention:
    // "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
    static constexpr char kHex[] = "0123456789abcdef";
    auto bytes = reinterpret_cast<const unsigned char*>(&u.bytes[0]);
    char buf[37];
    int  p = 0;
    auto emit = [&](int n) {
        for (int i = 0; i < n; ++i) {
            buf[p++] = kHex[(bytes[0] >> 4) & 0x0f];
            buf[p++] = kHex[bytes[0] & 0x0f];
            ++bytes;
        }
    };
    emit(4); buf[p++] = '-';
    emit(2); buf[p++] = '-';
    emit(2); buf[p++] = '-';
    emit(2); buf[p++] = '-';
    emit(6);
    buf[p] = 0;
    return std::string("GPU-") + buf;
}

}  // namespace

std::unique_ptr<Gpus>& Gpus::instance_holder() {
    static std::unique_ptr<Gpus> ptr;
    return ptr;
}

void Gpus::init(EventBus& bus,
                const std::unordered_map<std::string, int>& split_by_uuid) {
    auto& holder = instance_holder();
    if (holder) throw GpusError("Gpus::init called twice");

    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess) {
        throw GpusError(
            std::string("cudaGetDeviceCount failed: ")
            + cudaGetErrorString(err));
    }
    if (device_count <= 0) {
        throw GpusError("no CUDA devices visible");
    }

    holder.reset(new Gpus());
    int logical = 0;   // logical scheduler index, contiguous across all lanes
    for (int i = 0; i < device_count; ++i) {
        cudaDeviceProp props{};
        if (cudaGetDeviceProperties(&props, i) != cudaSuccess) {
            spdlog::warn("Gpus::init: cudaGetDeviceProperties({}) failed; skipping", i);
            continue;
        }
        std::string uuid = uuid_to_canonical(props.uuid);
        std::string name = props.name;

        // GPU-split width for THIS physical device (config keyed by UUID). Clamp to
        // >= 1; N>1 expands the card into N logical lanes sharing cuda_index i.
        int splits = 1;
        if (auto it = split_by_uuid.find(uuid); it != split_by_uuid.end())
            splits = std::max(1, it->second);

        for (int slot = 0; slot < splits; ++slot) {
            auto gpu = std::make_unique<Gpu>(logical, /*cuda_index=*/i,
                                             /*split_slot=*/slot, /*split_count=*/splits,
                                             uuid, name, props, &bus);
            spdlog::info("Gpus: logical #{} -> cuda:{} {} ({}) split {}/{} cc={}.{} arch={} numa={}",
                         logical, i, gpu->name(), gpu->uuid(),
                         slot + 1, splits,
                         props.major, props.minor,
                         to_string(gpu->arch()),
                         gpu->cpu_numa_node());
            holder->gpus_.push_back(std::move(gpu));
            ++logical;
        }
    }
    if (holder->gpus_.empty()) {
        holder.reset();
        throw GpusError("CUDA devices visible but none enumerable");
    }
}

void Gpus::reset_for_tests() {
    instance_holder().reset();
}

Gpus& Gpus::instance() {
    auto& holder = instance_holder();
    if (!holder) throw GpusError("Gpus::instance called before init");
    return *holder;
}

bool Gpus::initialised() {
    return static_cast<bool>(instance_holder());
}

Gpu& Gpus::operator[](int index) {
    if (index < 0 || static_cast<std::size_t>(index) >= gpus_.size()) {
        throw GpusError(
            "Gpus[]: index " + std::to_string(index) + " out of range (count="
            + std::to_string(gpus_.size()) + ")");
    }
    return *gpus_[static_cast<std::size_t>(index)];
}

const Gpu& Gpus::operator[](int index) const {
    if (index < 0 || static_cast<std::size_t>(index) >= gpus_.size()) {
        throw GpusError(
            "Gpus[]: index " + std::to_string(index) + " out of range (count="
            + std::to_string(gpus_.size()) + ")");
    }
    return *gpus_[static_cast<std::size_t>(index)];
}

Gpu* Gpus::by_uuid(std::string_view uuid) {
    for (auto& g : gpus_) if (g->uuid() == uuid) return g.get();
    return nullptr;
}

std::vector<Gpu*> Gpus::filter(std::function<bool(const Gpu&)> pred) {
    std::vector<Gpu*> out;
    out.reserve(gpus_.size());
    for (auto& g : gpus_) if (pred(*g)) out.push_back(g.get());
    return out;
}

std::vector<Gpu*> Gpus::all() {
    std::vector<Gpu*> out;
    out.reserve(gpus_.size());
    for (auto& g : gpus_) out.push_back(g.get());
    return out;
}

}  // namespace foxburrow
