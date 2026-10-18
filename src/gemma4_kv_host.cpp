#include "foxburrow/gemma4_kv_host.hpp"

#include "foxburrow/component_id.hpp"
#include "foxburrow/model.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/weights.hpp"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace foxburrow::gemma4 {

namespace {

// Pages a segment holds at most: 40 MiB, coarse enough that the host pool's
// victim scans stay cheap on slow CPUs (REQUIREMENTS 30).
constexpr std::size_t kSegmentPages = 64;

ModelType kv_type() { return ModelType{ModelFamily::Unknown, ModelRole::LlmKv}; }

// A write-back whose pages were all taken or gone by the time its RAM was found.
struct NothingLeft {};

}  // namespace

// The KV manager the segments report to while it lives, and the keys of the
// segments written, so the tier's end can let them go.
struct KvHostTier::Shared {
    std::mutex mu;
    KvManager* kv = nullptr;
    std::unordered_set<ContentKey, ContentKeyHash> keys;   // (a segment's end takes its own out)
};

// A segment of pages in RAM: a host-only master in the `llm-kv` pool. Its
// end (the pool dropped it, or the tier let it go) tells the KV manager its
// pages are gone.
class KvHostSegment final : public HostOnlyModel {
public:
    KvHostSegment(ContentKey key, std::weak_ptr<KvHostTier::Shared> shared, std::uint64_t id,
                  std::vector<std::pair<int, Digest>> pages, std::shared_ptr<HostWeightSlab> storage, std::size_t page_bytes)
        : HostOnlyModel(std::move(key)), shared_(std::move(shared)), id_(id), pages_(std::move(pages)),
          storage_(std::move(storage)), page_bytes_(page_bytes) {}
    ~KvHostSegment() override {
        if (const auto shared = shared_.lock()) {
            std::lock_guard lock(shared->mu);
            shared->keys.erase(key());
            if (shared->kv) shared->kv->forget_host(id_, pages_);
        }
    }
    std::size_t host_bytes() const noexcept override { return storage_ ? storage_->capacity() : 0; }
    void for_each_host_alloc(const HostAllocationVisitor& visit) const override {
        if (storage_) visit(storage_.get(), storage_->capacity(), storage_->accounting_owner());
    }
    const std::uint8_t* page(std::int32_t slot) const {
        return storage_->data() + static_cast<std::size_t>(slot) * page_bytes_;
    }

private:
    std::weak_ptr<KvHostTier::Shared> shared_;
    std::uint64_t id_;
    std::vector<std::pair<int, Digest>> pages_;
    std::shared_ptr<HostWeightSlab> storage_;
    std::size_t page_bytes_;
};

KvHostTier::KvHostTier(KvManager& kv, const torch::Tensor& pool)
    : kv_(kv), pool_(pool), device_(pool.device().index()),
      page_bytes_(static_cast<std::size_t>(pool[0].numel()) * pool.element_size()), shared_(std::make_shared<Shared>()) {
    (void)ModelCache::system().pool_for(kv_type());   // (throws when no pool takes `llm-kv`)
    shared_->kv = &kv_;
    kv_.enable_host_tier();
    writer_ = std::thread([this] { write_back(); });
}

KvHostTier::~KvHostTier() {
    {
        std::lock_guard lock(mu_);
        stopping_ = true;
    }
    cv_.notify_all();
    if (writer_.joinable()) writer_.join();
    std::vector<ContentKey> keys;
    {
        // (the KV manager hears no more of its segments, which may outlive it)
        std::lock_guard lock(shared_->mu);
        shared_->kv = nullptr;
        keys.assign(shared_->keys.begin(), shared_->keys.end());
        shared_->keys.clear();
    }
    // Their pages are no use to anyone now: the RAM goes back.
    try {
        auto& host = ModelCache::system().pool_for(kv_type());
        for (const auto& key : keys) host.erase(key);
    } catch (const std::exception& e) {
        spdlog::warn("gemma4 kv tier: its segments were not let go: {}", e.what());
    }
}

void KvHostTier::write_back() {
    try {
        C10_CUDA_CHECK(cudaSetDevice(device_));
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
        const auto stream = c10::cuda::getStreamFromPool(false, static_cast<c10::DeviceIndex>(device_));
        auto& host = ModelCache::system().pool_for(kv_type());
        auto& ring = PinnedStagingRing::instance();
        auto* base = static_cast<std::uint8_t*>(pool_.data_ptr());
        std::uint64_t next = 1;
        bool warned = false;
        for (;;) {
            {
                std::unique_lock lock(mu_);
                cv_.wait_for(lock, std::chrono::milliseconds(50), [&] { return stopping_; });
                if (stopping_) return;
            }
            for (;;) {
                const auto candidates = kv_.take_writebacks(kSegmentPages);
                if (candidates.empty()) break;
                const auto id = next++;
                ContentKey key;
                key.ref = ModelRef{ModelFamily::Unknown, ModelSubkind::Gemma4KvPages,
                                   "llm-kv-" + std::to_string(device_) + "-" + std::to_string(id)};
                key.hash = payload_hash_of(key.ref.label);
                std::shared_ptr<KvHostSegment> segment;
                std::vector<KvManager::WriteBack> batch;   // the pages claimed: copied, and given back below
                try {
                    const auto made = host.get_or_produce(key, [&]() -> std::shared_ptr<ModelBase> {
                        // The RAM first, with nothing marked yet: finding it
                        // may drop older segments, whose end takes the KV
                        // manager's lock, while a taker of a marked page may
                        // hold that lock waiting for its copy.
                        const auto bytes = page_bytes_ * candidates.size();
                        auto storage = HostWeightSlab::make(bytes, host.storage_allocator(key)(bytes));
                        if (!storage) throw std::bad_alloc();
                        // Then the pages still to copy, a page at a time
                        // through the staging ring (no lock: each given back
                        // to a taker as soon as its bytes are out), into
                        // their slots.
                        batch = kv_.claim_writebacks(candidates);
                        if (batch.empty()) throw NothingLeft{};   // (taken or gone meanwhile: no segment)
                        std::vector<std::pair<int, Digest>> meta;
                        meta.reserve(batch.size());
                        for (const auto& b : batch) {
                            ring.copy_d2h(storage->data() + static_cast<std::size_t>(b.slot) * page_bytes_,
                                          base + static_cast<std::size_t>(b.page) * page_bytes_, page_bytes_,
                                          stream.stream(), device_);
                            kv_.copied(b.page);
                            meta.emplace_back(b.group, b.key);
                        }
                        return std::make_shared<KvHostSegment>(key, shared_, id, std::move(meta), std::move(storage),
                                                               page_bytes_);
                    });
                    segment = std::dynamic_pointer_cast<KvHostSegment>(made);
                    if (segment) {
                        std::lock_guard lock(shared_->mu);
                        shared_->keys.insert(key);
                    }
                } catch (const HostCapacityUnavailable&) {
                    // (no room in RAM now: these pages are not kept)
                } catch (const NothingLeft&) {
                } catch (const std::exception& e) {
                    if (!warned) spdlog::warn("gemma4 kv tier: pages not written to RAM: {}", e.what());
                    warned = true;
                }
                // (every claimed page given back to takers, kept or not: a
                // copy that threw left the rest marked)
                for (const auto& b : batch) kv_.copied(b.page);
                kv_.finish_writebacks(batch, id, segment ? std::weak_ptr<void>(segment) : std::weak_ptr<void>());
            }
        }
    } catch (const std::exception& e) {
        spdlog::error("gemma4 kv tier: the write-back thread stopped: {}", e.what());
    }
}

void KvHostTier::restore(at::cuda::CUDAEvent& after) {
    auto restores = kv_.take_restores();
    if (restores.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const auto stream = c10::cuda::getStreamFromPool(false, static_cast<c10::DeviceIndex>(device_));
    after.block(stream);
    auto& ring = PinnedStagingRing::instance();
    auto* base = static_cast<std::uint8_t*>(pool_.data_ptr());
    for (const auto& r : restores) {
        const auto* segment = static_cast<const KvHostSegment*>(r.pin.get());
        ring.copy_h2d(base + static_cast<std::size_t>(r.page) * page_bytes_, segment->page(r.from.slot), page_bytes_,
                      stream.stream(), device_);
    }
    stream.synchronize();
    kv_.restored(restores);
    spdlog::info("gemma4 kv tier: {} pages ({:.0f} MiB) back from RAM in {:.1f} ms", restores.size(),
                 static_cast<double>(restores.size() * page_bytes_) / (1u << 20),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    // (the segments let go here, after the KV manager's lock: a segment's end takes it)
}

}  // namespace foxburrow::gemma4
