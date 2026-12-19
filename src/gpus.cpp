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

        // Only explicitly enabled UUIDs receive execution lanes. Keep card
        // identities indexed by native CUDA ordinal, including disabled cards.
        const auto enabled = split_by_uuid.find(uuid);
        const int splits = enabled == split_by_uuid.end() ? 0 : enabled->second;
        if (enabled != split_by_uuid.end() && splits < 1)
            throw GpusError("parallel_stages must be positive for " + uuid);

        // ONE Gpu per physical device, however many lanes it is split into.
        // cards_ is indexed by cuda ordinal, so it must stay dense even if a
        // device was skipped above.
        auto card = std::make_unique<Gpu>(i, uuid, name, props, &bus);
        Gpu* card_ptr = card.get();
        if (holder->cards_.size() <= static_cast<std::size_t>(i))
            holder->cards_.resize(static_cast<std::size_t>(i) + 1);
        holder->cards_[static_cast<std::size_t>(i)] = std::move(card);

        for (int slot = 0; slot < splits; ++slot) {
            auto lane = std::make_unique<Lane>(logical, *card_ptr, slot, splits);
            card_ptr->add_lane_index(logical);
            spdlog::info("Gpus: lane #{} -> cuda:{} {} ({}) split {}/{} cc={}.{} arch={} numa={}",
                         logical, i, card_ptr->name(), card_ptr->uuid(),
                         slot + 1, splits,
                         props.major, props.minor,
                         to_string(card_ptr->arch()),
                         card_ptr->cpu_numa_node());
            holder->lanes_.push_back(std::move(lane));
            ++logical;
        }
    }
    if (holder->lanes_.empty()) {
        holder.reset();
        throw GpusError("no enabled CUDA device has an execution lane");
    }
    // A gap here means cudaGetDeviceProperties failed for a device in the
    // middle of the range, leaving a null in a vector indexed by ordinal.
    for (std::size_t k = 0; k < holder->cards_.size(); ++k) {
        if (!holder->cards_[k]) {
            holder.reset();
            throw GpusError("cuda:" + std::to_string(k) +
                            " could not be enumerated; ordinals must be dense");
        }
    }
    holder->assert_lane_card_consistency();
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

void Gpus::mark_job_reservations_terminal(const std::string& job, std::uint64_t attempt) {
    for (auto& card : cards_)
        if (card) card->mark_job_reservation_terminal(job, attempt);
}

void Gpus::mark_job_reservations_weights_done(const std::string& job, std::uint64_t attempt) {
    for (auto& card : cards_)
        if (card) card->mark_job_reservation_weights_done(job, attempt);
}

void Gpus::move_job_reservation(const std::string& job, std::uint64_t attempt, int cuda_index) {
    for (auto& card : cards_)
        if (card && card->cuda_index() != cuda_index)
            card->release_job_reservation(job, attempt);
}

Gpu* Gpus::card_holding_job(const std::string& job, std::uint64_t attempt) {
    for (auto& card : cards_)
        if (card && card->has_job_reservation(job, attempt)) return card.get();
    return nullptr;
}

Lane& Gpus::lane(int logical_index) {
    if (logical_index < 0 || static_cast<std::size_t>(logical_index) >= lanes_.size()) {
        throw GpusError(
            "Gpus::lane: scheduler slot " + std::to_string(logical_index) +
            " out of range (lane_count=" + std::to_string(lanes_.size()) + ")");
    }
    return *lanes_[static_cast<std::size_t>(logical_index)];
}

const Lane& Gpus::lane(int logical_index) const {
    return const_cast<Gpus*>(this)->lane(logical_index);
}

Gpu& Gpus::card(int cuda_index) {
    if (cuda_index < 0 || static_cast<std::size_t>(cuda_index) >= cards_.size()) {
        throw GpusError(
            "Gpus::card: cuda ordinal " + std::to_string(cuda_index) +
            " out of range (card_count=" + std::to_string(cards_.size()) + ")");
    }
    return *cards_[static_cast<std::size_t>(cuda_index)];
}

const Gpu& Gpus::card(int cuda_index) const {
    return const_cast<Gpus*>(this)->card(cuda_index);
}

void Gpus::release_tagger_records() noexcept {
    for (const auto& card : cards_)
        if (card) card->release_tagger_record();
}

Gpu* Gpus::by_uuid(std::string_view uuid) {
    for (auto& g : cards_) if (g->uuid() == uuid) return g.get();
    return nullptr;
}

std::vector<Gpu*> Gpus::filter(std::function<bool(const Gpu&)> pred) {
    std::vector<Gpu*> out;
    out.reserve(cards_.size());
    for (auto& g : cards_) if (pred(*g)) out.push_back(g.get());
    return out;
}

std::vector<Gpu*> Gpus::all() {
    std::vector<Gpu*> out;
    out.reserve(cards_.size());
    for (auto& g : cards_) out.push_back(g.get());
    return out;
}

std::vector<Lane*> Gpus::all_lanes() {
    std::vector<Lane*> out;
    out.reserve(lanes_.size());
    for (auto& l : lanes_) out.push_back(l.get());
    return out;
}

Lane& Gpus::add_tagger_lane(int cuda_index) {
    auto& target = card(cuda_index);
    if (target.lane_indices().empty())
        throw GpusError("cuda:" + std::to_string(cuda_index) + " has no scheduler slot: it cannot run a tagger");
    if (tagger_lanes_.size() < cards_.size()) tagger_lanes_.resize(cards_.size());
    auto& slot = tagger_lanes_[static_cast<std::size_t>(cuda_index)];
    if (slot) return *slot;
    // Its slot number on the card follows the scheduler slots': the
    // allocator's per-slot rows are keyed by it.
    const int slots = static_cast<int>(target.lane_indices().size());
    slot = std::make_unique<Lane>(target.lane_indices().front(), target, slots, slots, /*tagger=*/true);
    // A crash-note slot no scheduler slot uses (they use their index).
    slot->set_crash_slot(static_cast<int>(lanes_.size()) + cuda_index);
    spdlog::info("Gpus: tagger lane -> cuda:{} {} (slot {} of the card, policy of lane #{})",
                 cuda_index, target.name(), slots, slot->index());
    return *slot;
}

Lane* Gpus::tagger_lane(int cuda_index) {
    if (cuda_index < 0 || static_cast<std::size_t>(cuda_index) >= tagger_lanes_.size()) return nullptr;
    return tagger_lanes_[static_cast<std::size_t>(cuda_index)].get();
}

std::vector<Lane*> Gpus::tagger_lanes() {
    std::vector<Lane*> out;
    for (auto& lane : tagger_lanes_)
        if (lane) out.push_back(lane.get());
    return out;
}

void Gpus::stop_probes() {
    for (auto& c : cards_) if (c) c->stop_probes();
}

void Gpus::assert_lane_card_consistency() const {
    // Every lane sharing a cuda_index must observe the SAME Gpu object. If two
    // did not, each would keep a private ledger of one card's memory and the
    // allocator would end up fenced at a fraction of it -- silently, and only
    // under a split config, which no soak on a split-free fleet can catch.
    std::unordered_map<int, const Gpu*> seen;
    for (const auto& l : lanes_) {
        const Gpu* c = &l->card();
        auto [it, fresh] = seen.emplace(c->cuda_index(), c);
        if (!fresh && it->second != c) {
            throw GpusError(
                "Gpus: lane " + std::to_string(l->index()) + " and an earlier lane on cuda:" +
                std::to_string(c->cuda_index()) +
                " observe DIFFERENT Gpu objects — split-brain residency");
        }
    }
    // Disabled cards deliberately have no lanes, probes, or allocation arena.
}

}  // namespace foxburrow
