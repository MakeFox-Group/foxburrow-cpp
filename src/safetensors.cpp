#include "foxburrow/safetensors.hpp"
#include "foxburrow/failure.hpp"
#include "foxburrow/model_file_unreadable.hpp"
#include "foxburrow/stage_resource_plan.hpp"   // PlannedBeforePreparation
#include "foxburrow/safetensors_metadata.hpp"
#include "foxburrow/io_meter.hpp"   // disk-read phase accounting
#include "foxburrow/runtime_tuning.hpp"   // [defaults] cold-read threads/granularity

#include "foxburrow/dtype.hpp"
#include "foxburrow/weights.hpp"   // checked host storage ownership
#include "foxburrow/numa.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/model_loader_gate.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>


#include <chrono>
#include <spdlog/spdlog.h>

#include <atomic>
#include <algorithm>
#include <exception>
#include <future>
#include <vector>
#include <unordered_set>
#include <thread>
#include <mutex>
#include <map>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <system_error>

namespace foxburrow {

// A SafetensorsFile is a RAM-resident copy of a file's data section, not a
// view of the file. open() reads everything into a buffer this object owns and
// closes the descriptor before returning; no fd and no mmap survive it. H2D
// copies use the pinned source directly or pass pageable storage through the
// PinnedStagingRing.

namespace {

// A selected open reads the gap between two selected tensors when it is at
// most this, as one sequential read, instead of seeking. Shared by the funded
// layout (selected_storage_bytes) and the read, which must be one computation.
constexpr std::size_t kSelectedBridgeGap = 16u << 20;

class PreparedFileModel final : public HostOnlyModel {
public:
    PreparedFileModel(ContentKey key, std::shared_ptr<SafetensorsFile> file)
        : HostOnlyModel(std::move(key)), file_(std::move(file)) {}
    std::size_t host_bytes() const noexcept override { return file_->host_bytes(); }
    void for_each_host_alloc(const HostAllocationVisitor& visit) const override {
        file_->for_each_host_alloc(visit);
    }
    const std::shared_ptr<SafetensorsFile>& file() const noexcept { return file_; }
private:
    std::shared_ptr<SafetensorsFile> file_;
};

std::mutex prepared_sources_mu;
std::unordered_map<std::string, std::weak_ptr<SafetensorsFile>> prepared_sources;
std::unordered_map<std::string, std::shared_future<std::shared_ptr<SafetensorsFile>>> preparing_sources;

std::shared_ptr<SafetensorsFile> shared_source_file(const std::string& content,
    const std::function<std::shared_ptr<SafetensorsFile>()>& produce) {
    std::shared_ptr<std::promise<std::shared_ptr<SafetensorsFile>>> producer;
    std::shared_future<std::shared_ptr<SafetensorsFile>> future;
    {
        std::lock_guard lock(prepared_sources_mu);
        if (const auto known = prepared_sources.find(content); known != prepared_sources.end())
            if (auto file = known->second.lock()) return file;
        if (const auto pending = preparing_sources.find(content); pending != preparing_sources.end()) {
            future = pending->second;
        } else {
            producer = std::make_shared<std::promise<std::shared_ptr<SafetensorsFile>>>();
            future = producer->get_future().share();
            prepared_sources.try_emplace(content);
            preparing_sources.emplace(content, future);
        }
    }
    if (!producer) return future.get();
    try {
        auto file = produce();
        {
            std::lock_guard lock(prepared_sources_mu);
            prepared_sources.at(content) = file;
        }
        producer->set_value(file);
        {
            std::lock_guard lock(prepared_sources_mu);
            preparing_sources.erase(content);
            std::erase_if(prepared_sources, [](const auto& item) {
                return item.second.expired() && !preparing_sources.contains(item.first);
            });
        }
        return file;
    } catch (...) {
        producer->set_exception(std::current_exception());
        std::lock_guard lock(prepared_sources_mu);
        preparing_sources.erase(content);
        throw;
    }
}


// THE UNREADABLE LIST (model_file_unreadable.hpp): each path once, until the registry's watcher takes it
std::mutex unreadable_mu;
std::map<std::filesystem::path, bool> unreadable_paths;   // (path -> a read of it failed)

}  // namespace

void throw_model_file_error(int err, const std::filesystem::path& path, std::string_view op) {
    std::string operation = std::string(op) + "(" + path.string() + ")";
    if (machine_errno(err))
        throw JobFailure(ErrorReason::HostFull, std::system_error(err, std::generic_category(), operation).what());
    try {
        std::lock_guard lock(unreadable_mu);
        unreadable_paths[path] |= op == "pread";
    } catch (...) {}   // (out of memory noting it: the failure itself is still said)
    throw ModelFileUnreadable(err, path, std::move(operation));
}

void throw_model_file_changed(const std::filesystem::path& path, const std::string& message) {
    try {
        std::lock_guard lock(unreadable_mu);
        unreadable_paths[path] = true;   // (a read: the watcher judges it by its version)
    } catch (...) {}   // (out of memory noting it: the failure itself is still said)
    throw JobFailure(ErrorReason::ModelFileChanged, message);
}

std::vector<UnreadableFile> take_model_files_unreadable() {
    std::map<std::filesystem::path, bool> taken;
    {
        std::lock_guard lock(unreadable_mu);
        taken.swap(unreadable_paths);
    }
    std::vector<UnreadableFile> files;
    files.reserve(taken.size());
    for (auto& [path, read_failed] : taken) files.push_back(UnreadableFile{path, read_failed});
    return files;
}

FileVersion descriptor_version_now(int fd, const std::filesystem::path& path) {
    errno = 0;
    auto version = FileVersion::read_descriptor(fd);
    if (!version) throw_model_file_error(errno ? errno : EIO, path, "stat");
    return *version;
}

std::optional<FileVersion> model_file_version_now(const std::filesystem::path& path) {
    std::error_code error;
    auto version = FileVersion::read(path, error);
    if (!version) throw_model_file_error(error ? error.value() : ENOENT, path, "stat");
    return version;
}

std::shared_ptr<SafetensorsFile> ModelSource::read() const {
    std::lock_guard lock(cell_->mu);
    if (auto resident = cell_->resident.lock()) return resident;
    // A previously cached loader closure can carry an older Cell for the same
    // immutable contents. Reattach the currently prepared physical source; no
    // stat, header read, hashing or disk operation occurs here.
    if (cell_->content_sha256) {
        std::lock_guard sources_lock(prepared_sources_mu);
        const auto found = prepared_sources.find(*cell_->content_sha256 + ":" + selection_tag_);
        if (found != prepared_sources.end()) {
            if (auto resident = found->second.lock()) {
                cell_->resident = resident;
                return resident;
            }
        }
    }
    throw PlannedBeforePreparation("model source reached execution before host preparation: " + path_.string());
}

std::shared_ptr<ModelBase> ModelSource::prepare(const ModelRef& role,
    const SafetensorsFile::TensorPreparations& tensors) const {
    if (!captured_version_)
        throw std::logic_error("model source unavailable at preparation: " + path_.string());
    (void)header(); // freeze retained metadata on the CPU preparation stage
    const std::string content = content_tag();
    const std::string storage_key = content + ":" + selection_tag_;
    ContentKey key;
    key.ref = role;
    key.ref.label = path_.filename().string();
    key.hash = payload_hash_of(storage_key + ":host-source-v2");
    auto& pool = ModelCache::system().pool_for(key.type());
    auto owner = pool.get_or_prepare(key, [&](ModelPool::Preparation& preparation) {
        bool produced = false;
        auto file = shared_source_file(storage_key, [&] {
            if (selection_tag_ != "0:") {
                std::shared_future<std::shared_ptr<SafetensorsFile>> whole_pending;
                {
                    std::lock_guard lock(prepared_sources_mu);
                    const auto whole_key = content + ":0:";
                    const auto whole = prepared_sources.find(whole_key);
                    if (whole != prepared_sources.end())
                        if (auto existing = whole->second.lock()) return existing;
                    const auto pending = preparing_sources.find(whole_key);
                    if (pending != preparing_sources.end()) whole_pending = pending->second;
                }
                if (whole_pending.valid()) return whole_pending.get();
            }
            produced = true;
            std::optional<ModelLoaderGate::Token> disk;
            auto source = SafetensorsFile::open_selected(path_, prefixes_, captured_version_,
                [&](const SafetensorsFile& header, std::size_t bytes) {
                    const auto converted = header.planned_conversion_bytes(tensors);
                    if (bytes > SIZE_MAX - converted)
                        throw JobFailure(ErrorReason::ModelUnusable, "prepared source layout overflow");
                    preparation.reserve(bytes + converted);
                    auto storage = preparation.storage(bytes);
                    disk.emplace(model_loader_gate().acquire());
                    return storage;
                });
            disk.reset();
            source->set_storage_allocator(pool.storage_allocator(key));
            source->prepare_tensors(tensors, [&](std::size_t bytes) {
                return preparation.storage(bytes);
            });
            return source;
        });
        // Cross-pool consumers share the same physical source and its original
        // funding ledger; their cache row neither duplicates nor refunds it.
        if (!produced) preparation.reserve(0);
        return std::make_shared<PreparedFileModel>(key, std::move(file));
    });
    auto typed = std::dynamic_pointer_cast<PreparedFileModel>(owner);
    if (!typed) throw std::logic_error("prepared source content belongs to another model type");
    // A warm raw source may have been prepared for another component or dtype.
    // Its conversion latch coalesces just the missing transforms; cold producers
    // already performed these under their complete pre-read reservation.
    const auto generation = typed->file()->conversion_generation();
    try {
        typed->file()->prepare_tensors(tensors);
    } catch (const HostCapacityUnavailable& blocked) {
        // Another request may complete this exact transform on the retained
        // source. Its cache key already existed at refusal, so a missing-key
        // probe cannot observe that progress. Observe publication, not merely
        // allocation or a different transform, without pinning source storage.
        const auto ready = [source = std::weak_ptr<SafetensorsFile>(typed->file()),
                            generation, requested = tensors] {
            const auto current = source.lock();
            return current && current->conversion_generation() != generation &&
                current->planned_conversion_bytes(requested) == 0;
        };
        throw HostCapacityUnavailable(*blocked.pool, blocked.pool->id(), blocked.requested_bytes,
            blocked.retained_bytes, blocked.limit_bytes, blocked.missing_key, blocked.ticket, ready);
    }
    {
        std::lock_guard lock(cell_->mu);
        cell_->resident = typed->file();
    }
    return owner;
}

std::vector<std::shared_ptr<ModelBase>> ModelSource::prepare_batch(
    const std::vector<PreparationRequest>& requests, const ModelRef& role, AdmissionCheck* admission,
    const std::vector<PreparationOutput>& outputs, const std::function<void()>& continuation,
    std::shared_ptr<ModelPool::HostReservation> fund) {
    struct Request {
        ModelSource source;
        SafetensorsFile::TensorPreparations tensors;
        std::shared_ptr<const SafetensorsFile> header;
        std::size_t raw_bytes;
        std::string storage_key, whole_key;
        ContentKey pool_key;
        bool unconditional = false;
        std::vector<ContentKey> satisfied_by;
    };
    std::vector<Request> planned;
    for (const auto& input : requests) {
        const auto& source = input.source;
        const auto& tensors = input.tensors;
        if (input.satisfied_by && std::none_of(outputs.begin(), outputs.end(), [&](const auto& output) {
                return output.key == *input.satisfied_by;
            })) throw std::logic_error("host source dependency has no declared derived output");
        const auto content = source.content_tag();
        const auto storage_key = content + ":" + source.selection_tag_;
        auto found = std::find_if(planned.begin(), planned.end(), [&](const auto& request) {
            return request.storage_key == storage_key;
        });
        if (found != planned.end()) {
            found->tensors.insert(found->tensors.end(), tensors.begin(), tensors.end());
            found->unconditional |= !input.satisfied_by;
            if (input.satisfied_by) found->satisfied_by.push_back(*input.satisfied_by);
            continue;
        }
        auto header = source.hdr();
        const auto raw_bytes = header->selected_storage_bytes(source.prefixes_);
        ContentKey key{role, payload_hash_of(storage_key + ":host-source-v2")};
        key.ref.label = source.path_.filename().string();
        planned.push_back({source, tensors, std::move(header), raw_bytes, storage_key, content + ":0:",
            std::move(key), !input.satisfied_by, input.satisfied_by ? std::vector<ContentKey>{*input.satisfied_by} : std::vector<ContentKey>{}});
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        if (outputs[i].peak_bytes < outputs[i].destination_bytes)
            throw std::logic_error("host derived output peak is below its destination");
        for (std::size_t j = 0; j < i; ++j)
            if (outputs[i].key == outputs[j].key)
                throw std::logic_error("host recipe declares a derived output twice");
    }
    // Stable source order also prevents two overlapping batches waiting on
    // source producers in opposite orders.
    std::sort(planned.begin(), planned.end(), [](const auto& a, const auto& b) {
        return a.storage_key < b.storage_key;
    });
    auto& pool = ModelCache::system().pool_for(ModelType::of(role));
    struct Snapshot {
        std::size_t bytes = 0, final_bytes = 0;
        std::vector<bool> needed;
        std::vector<std::shared_ptr<ModelBase>> derived;
        std::vector<PreparationOutput::Quote> output_quotes;
        std::vector<std::shared_ptr<SafetensorsFile>> files;
        std::vector<std::shared_ptr<ModelBase>> owners;
        std::vector<const void*> allocations;
    };
    const auto snapshot = [planned, outputs, pool_ptr = &pool] {
        Snapshot result;
        const auto add = [&](std::size_t bytes) {
            if (bytes > SIZE_MAX - result.bytes)
                throw JobFailure(ErrorReason::ModelUnusable, "host source transaction peak overflow");
            result.bytes += bytes;
        };
        for (const auto& output : outputs) {
            auto owner = ModelCache::system().pool_for(output.key.type()).get(output.key);
            if (owner) owner->for_each_host_alloc([&](const void* identity, std::size_t, const void*) {
                if (identity) result.allocations.push_back(identity);
            });
            PreparationOutput::Quote quote;
            if (!owner) {
                quote = output.quote ? output.quote()
                    : PreparationOutput::Quote{output.destination_bytes, output.peak_bytes, {}, {}};
                if (quote.peak_bytes < quote.destination_bytes)
                    throw std::logic_error("host derived dynamic peak is below its destination");
                result.allocations.insert(result.allocations.end(), quote.allocation_ids.begin(), quote.allocation_ids.end());
            }
            result.output_quotes.push_back(std::move(quote));
            result.derived.push_back(std::move(owner));
        }
        const auto warm = [&](const ContentKey& key) {
            for (std::size_t i = 0; i < outputs.size(); ++i)
                if (outputs[i].key == key) return static_cast<bool>(result.derived[i]);
            return false;
        };
        std::unordered_map<SafetensorsFile*, SafetensorsFile::TensorPreparations> conversions;
        for (const auto& request : planned) {
            const bool needed = request.unconditional || std::any_of(request.satisfied_by.begin(),
                request.satisfied_by.end(), [&](const auto& key) { return !warm(key); });
            result.needed.push_back(needed);
            if (!needed) continue;
            if (auto owner = pool_ptr->get(request.pool_key)) result.owners.push_back(std::move(owner));
            std::shared_ptr<SafetensorsFile> file;
            {
                std::lock_guard lock(prepared_sources_mu);
                for (const auto* key : {&request.storage_key, &request.whole_key}) {
                    const auto found = prepared_sources.find(*key);
                    if (found != prepared_sources.end()) file = found->second.lock();
                    if (file) break;
                }
            }
            if (file) {
                auto& requested = conversions[file.get()];
                requested.insert(requested.end(), request.tensors.begin(), request.tensors.end());
                file->for_each_host_alloc([&](const void* identity, std::size_t, const void*) {
                    if (identity) result.allocations.push_back(identity);
                });
                result.files.push_back(std::move(file));
            } else {
                add(request.raw_bytes);
                add(request.header->planned_conversion_bytes(request.tensors));
            }
        }
        for (const auto& [file, tensors] : conversions) add(file->planned_conversion_bytes(tensors));
        result.final_bytes = result.bytes;
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            if (result.derived[i]) continue;
            const auto& quote = result.output_quotes[i];
            if (quote.peak_bytes > SIZE_MAX - result.final_bytes)
                throw JobFailure(ErrorReason::ModelUnusable, "host derived recipe peak overflow");
            result.bytes = std::max(result.bytes, result.final_bytes + quote.peak_bytes);
            result.final_bytes += quote.destination_bytes;
        }
        return result;
    };
    const AdmissionCheck feasible = [snapshot, pool_ptr = &pool](std::size_t additional,
        const std::shared_ptr<HostAdmissionTicket>& ticket) {
        const auto retained = snapshot();
        if (additional > SIZE_MAX - retained.final_bytes)
            throw JobFailure(ErrorReason::ModelUnusable, "compound host peak overflow");
        return pool_ptr->can_admit(std::max(retained.bytes, retained.final_bytes + additional), {}, ticket, retained.allocations);
    };
    if (admission) *admission = feasible;
    try {
        // These holds survive reservation and publication. An eviction cannot
        // remove the source bytes on which the exact missing-peak quote relies.
        const auto retained = snapshot();
        // A fund is spent by the first attempt; a retry reserves afresh.
        ModelPool::Transaction transaction(pool, retained.bytes, std::move(fund));
        std::vector<std::shared_ptr<ModelBase>> owners;
        owners.reserve(planned.size());
        for (std::size_t i = 0; i < planned.size(); ++i) {
            if (!retained.needed[i]) continue;
            const auto& request = planned[i];
            owners.push_back(request.source.prepare(role, request.tensors));
        }
        if (continuation) continuation();
        return owners;
    } catch (const HostCapacityUnavailable& blocked) {
        // This predicate retains only metadata. A fresh snapshot protects actual
        // prerequisites while quoting the entire batch, then drops those holds.
        const auto ready = [feasible, ticket = blocked.ticket] { return feasible(0, ticket); };
        throw HostCapacityUnavailable(pool, pool.id(), blocked.requested_bytes,
            blocked.retained_bytes, blocked.limit_bytes, std::nullopt, blocked.ticket, {}, ready);
    }
}

std::size_t SafetensorsFile::selected_storage_bytes(const std::vector<std::string>& prefixes) const {
    std::vector<const TensorEntry*> entries;
    for (const auto& [name, entry] : index_)
        if (entry.bytes && std::any_of(prefixes.begin(), prefixes.end(),
                [&](const auto& prefix) { return name.starts_with(prefix); }))
            entries.push_back(&entry);
    std::sort(entries.begin(), entries.end(), [](const auto* a, const auto* b) {
        return a->data_offset < b->data_offset;
    });
    std::size_t bytes = 0, end = 0;
    bool first = true;
    // Same gap-bridging rule as the selected read below (kSelectedBridgeGap):
    // the funded layout and the read layout must be one computation.
    for (const auto* entry : entries) {
        if (first || entry->data_offset > end + kSelectedBridgeGap) {
            if (bytes > SIZE_MAX - 63)
                throw JobFailure(ErrorReason::ModelUnusable, "selected tensor alignment overflow");
            bytes = (bytes + 63) & ~std::size_t(63);
            end = entry->data_offset;
            first = false;
        }
        if (entry->bytes > SIZE_MAX - entry->data_offset)
            throw JobFailure(ErrorReason::ModelUnusable, "selected tensor extent overflow");
        const auto next = std::max(end, entry->data_offset + entry->bytes);
        if (next - end > SIZE_MAX - bytes)
            throw JobFailure(ErrorReason::ModelUnusable, "selected tensor storage overflow");
        bytes += next - end;
        end = next;
    }
    return HostWeightSlab::aligned_bytes(bytes);
}

std::size_t SafetensorsFile::host_bytes() const noexcept {
    std::lock_guard lock(ready_mu_);
    std::size_t bytes = resident_owner_ ? resident_owner_->capacity() : 0;
    for (const auto& storage : ready_storage_) bytes += storage->capacity();
    return bytes;
}

void SafetensorsFile::for_each_host_alloc(const HostAllocationVisitor& visit) const {
    std::lock_guard lock(ready_mu_);
    if (resident_owner_)
        visit(resident_owner_.get(), resident_owner_->capacity(), resident_owner_->accounting_owner());
    for (const auto& storage : ready_storage_)
        visit(storage.get(), storage->capacity(), storage->accounting_owner());
}

void SafetensorsFile::set_storage_allocator(StorageAllocator allocator) {
    std::lock_guard lock(ready_mu_);
    storage_allocator_ = std::move(allocator);
}

SafetensorsFile::StorageAllocator SafetensorsFile::storage_allocator() const {
    std::lock_guard lock(ready_mu_);
    return storage_allocator_;
}

std::vector<SafetensorsFile::PendingConversion> SafetensorsFile::conversion_plan_locked_(
    const TensorPreparations& tensors, std::size_t& total) const {
    std::vector<PendingConversion> pending;
    std::unordered_set<std::string> selected;
    total = 0;
    for (const auto& [source, dtype] : tensors) {
        const auto key = source + "@" + std::to_string(static_cast<int>(dtype));
        if (ready_.contains(key) || !selected.insert(key).second) continue;
        const auto entry = index_.find(source);
        if (entry == index_.end()) throw std::out_of_range("prepared tensor is missing: " + source);
        if (safetensors_dtype_to_torch(entry->second.dtype) == dtype) continue;
        std::size_t elements = 1;
        for (const auto dimension : entry->second.shape) {
            if (dimension < 0 || (dimension != 0 && elements > SIZE_MAX / static_cast<std::size_t>(dimension)))
                throw JobFailure(ErrorReason::ModelUnusable, "prepared host tensor dimensions overflow");
            elements *= static_cast<std::size_t>(dimension);
        }
        const auto element_bytes = static_cast<std::size_t>(c10::elementSize(dtype));
        if (elements > SIZE_MAX / element_bytes)
            throw JobFailure(ErrorReason::ModelUnusable, "prepared host tensor size overflow");
        const auto bytes = HostWeightSlab::aligned_bytes(elements * element_bytes);
        if (total > SIZE_MAX - bytes) throw JobFailure(ErrorReason::ModelUnusable, "prepared host layout overflow");
        total += bytes;
        pending.push_back({source, key, dtype, bytes});
    }
    return pending;
}

std::size_t SafetensorsFile::planned_conversion_bytes(const TensorPreparations& tensors) const {
    std::lock_guard lock(ready_mu_);
    std::size_t bytes = 0;
    (void)conversion_plan_locked_(tensors, bytes);
    return bytes;
}

void SafetensorsFile::prepare_tensors(const TensorPreparations& tensors, StorageAllocator allocator) {
    std::lock_guard conversion_lock(conversion_mu_);
    std::vector<PendingConversion> pending;
    std::size_t total = 0;
    {
        std::lock_guard lock(ready_mu_);
        if (!allocator) allocator = storage_allocator_;
        pending = conversion_plan_locked_(tensors, total);
    }
    if (pending.empty()) return;
    std::shared_ptr<HostWeightSlab> storage;
    if (total) {
        if (!allocator) throw std::logic_error("host preparation has no conversion funding: " + source_path_.string());
        storage = HostWeightSlab::make(total, allocator(total));
        if (!storage)
            throw JobFailure(ErrorReason::HostFull,
                             "prepared host layout allocation failed: " + source_path_.string());
    }
    std::vector<std::pair<std::string, torch::Tensor>> converted;
    converted.reserve(pending.size());
    for (const auto& entry : pending) {
        const auto source = materialize(entry.source);
        auto destination = entry.bytes
            ? torch::from_blob(storage->take(entry.bytes), source.sizes(), [storage](void*) {},
                               source.options().dtype(entry.dtype))
            : torch::empty(source.sizes(), source.options().dtype(entry.dtype));
        destination.copy_(source);
        converted.emplace_back(entry.key, std::move(destination));
    }
    std::lock_guard lock(ready_mu_);
    if (storage) ready_storage_.push_back(std::move(storage));
    for (auto& [key, tensor] : converted) ready_.emplace(std::move(key), std::move(tensor));
    conversion_generation_.fetch_add(1, std::memory_order_release);
}

std::shared_ptr<HostWeightSlab> SafetensorsFile::storage_for(const void* pointer) const {
    std::lock_guard lock(ready_mu_);
    if (resident_owner_ && resident_owner_->contains(pointer)) return resident_owner_;
    for (const auto& storage : ready_storage_)
        if (storage->contains(pointer)) return storage;
    return {};
}

SafetensorsReadSession::SafetensorsReadSession(std::filesystem::path path,
    std::shared_ptr<const SafetensorsFile> header)
    : path_(std::move(path)), header_(std::move(header)) {
    if (!header_) throw std::invalid_argument("bounded source reader requires verified metadata");
    fd_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw_model_file_error(errno, path_, "open");
    // (a failed fstat is its typed failure, never "changed"; the descriptor closed either way)
    try {
        if (descriptor_version_now(fd_, path_) != header_->source_version())
            throw_model_file_changed(path_, "bounded source reader version changed: " + path_.string());
    } catch (...) {
        ::close(fd_); fd_ = -1;
        throw;
    }
}
SafetensorsReadSession::~SafetensorsReadSession() { if (fd_ >= 0) ::close(fd_); }

void SafetensorsReadSession::verify_complete() const {
    const auto descriptor = descriptor_version_now(fd_, path_);
    const auto path = model_file_version_now(path_);
    if (descriptor != header_->source_version() || *path != descriptor)
        throw_model_file_changed(path_, "source changed during bounded preparation: " + path_.string());
}

void SafetensorsReadSession::read_into(std::string_view key,
    const torch::Tensor& destination, const std::shared_ptr<HostWeightSlab>& window) const {
    const auto entry = header_->get(key);
    if (!entry) throw std::out_of_range("bounded source tensor is missing: " + std::string(key));
    const auto stored = safetensors_dtype_to_torch(entry->dtype);
    const auto element_bytes = static_cast<std::size_t>(c10::elementSize(stored));
    if (!destination.defined() || !destination.device().is_cpu() || !destination.is_contiguous()
        || destination.sizes().vec() != entry->shape
        || static_cast<std::size_t>(destination.numel()) != entry->bytes / element_bytes)
        throw std::logic_error("bounded source destination differs from its declared tensor");
    if (!entry->bytes) return;
    const bool convert = destination.scalar_type() != stored;
    if (convert && (!window || window->capacity() < element_bytes))
        throw std::logic_error("bounded source conversion has no funded window");
    const auto offset = header_->header_bytes() + 8 + entry->data_offset;
    auto chunk = static_cast<std::size_t>(std::clamp(runtime_tuning().safetensors_read_chunk_mib, 1, 256)) << 20;
    if (convert) chunk = std::min(chunk, window->capacity());
    chunk -= chunk % element_bytes;
    IoScope meter(IoPhase::Disk, entry->bytes);
    const auto flat = destination.view({-1});
    std::size_t read = 0;
    while (read < entry->bytes) {
        const auto bytes = std::min(chunk, entry->bytes - read);
        auto* target = convert ? window->data()
            : static_cast<std::uint8_t*>(destination.data_ptr()) + read;
        std::size_t done = 0;
        while (done < bytes) {
            const auto count = ::pread(fd_, target + done, bytes - done,
                                      static_cast<off_t>(offset + read + done));
            if (count < 0 && errno == EINTR) continue;
            if (count < 0) throw_model_file_error(errno, path_, "pread");
            if (!count)
                throw_model_file_changed(path_, "short bounded source read: " + path_.string());
            done += static_cast<std::size_t>(count);
        }
        if (convert) {
            const auto elements = static_cast<int64_t>(bytes / element_bytes);
            const auto source = torch::from_blob(target, {elements}, [window](void*) {},
                torch::TensorOptions().device(torch::kCPU).dtype(stored));
            flat.narrow(0, static_cast<int64_t>(read / element_bytes), elements).copy_(source);
        }
        read += bytes;
    }
    bytes_read_.fetch_add(read, std::memory_order_relaxed);
}

std::shared_ptr<SafetensorsFile> SafetensorsFile::open(const std::filesystem::path& path,
                                                    std::optional<FileVersion> expected_version) {
    return open_impl(path, /*read_data=*/true, expected_version);
}

std::shared_ptr<SafetensorsFile> SafetensorsFile::open_selected(
    const std::filesystem::path& path, const std::vector<std::string>& prefixes,
    std::optional<FileVersion> expected_version, const BeforeRead& before_read) {
    return open_impl(path, true, expected_version, &prefixes, before_read);
}

std::shared_ptr<SafetensorsFile> SafetensorsFile::open_header_selected(
    const std::filesystem::path& path, const std::vector<std::string>& prefixes,
    std::optional<FileVersion> expected_version) {
    return open_impl(path, false, expected_version, &prefixes);
}

std::shared_ptr<SafetensorsFile> SafetensorsFile::open_header(const std::filesystem::path& path) {
    return open_impl(path, /*read_data=*/false, std::nullopt);
}

std::shared_ptr<SafetensorsFile> SafetensorsFile::open_impl(const std::filesystem::path& path,
                                                            bool read_data,
                                                            std::optional<FileVersion> expected_version,
                                                            const std::vector<std::string>* prefixes,
                                                            const BeforeRead& before_read) {
    auto self = std::shared_ptr<SafetensorsFile>(new SafetensorsFile());
    self->header_only_ = !read_data;
    self->debug_name_ = path.filename().string();
    self->source_path_ = path;
    const auto t_start = std::chrono::steady_clock::now();

    // OPEN ONLY WHILE READING. The descriptor's entire life is the read below:
    // it is opened here, the bytes are copied into memory WE own, and it is
    // closed before this function returns. No descriptor and no mapping outlive
    // open(), so a retained SafetensorsFile costs zero file handles no matter
    // how many of them the daemon keeps (prod 2026-08-16: 50 retained handles to
    // one VAE, 35 to a single LoRA, 1022/1024 used, every job failing "Too many
    // open files").
    //
    // WE DO NOT RELY ON THE PAGE CACHE. The previous design mmap'd the file and
    // let the kernel serve tensor reads as faults, which made every consumer's
    // correctness and speed depend on cache residency we neither own nor
    // control. The data section is now copied into our own buffer IN FULL before
    // anything reads a tensor out of it. Streaming means streaming TO THE GPU,
    // out of that buffer -- never a stream that faults back into host RAM behind
    // our back.
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw_model_file_error(errno, path, "open");
    struct FdCloser {
        int fd;
        ~FdCloser() { if (fd >= 0) ::close(fd); }
    } fd_closer{fd};

    const auto version = descriptor_version_now(fd, path);
    if (expected_version && version != *expected_version)
        throw_model_file_changed(path, "safetensors source differs from resolved content: " + path.string());
    self->source_version_ = version;
    self->map_size_ = static_cast<std::size_t>(version.size);

    if (self->map_size_ < 8) {
        throw JobFailure(ErrorReason::ModelUnusable, "File too small to be a safetensors archive: " + path.string());
    }

    // One sequential front-to-back pass. No WILLNEED: we are not asking the
    // kernel to cache anything for us, we are reading the bytes ourselves.
    ::posix_fadvise(fd, 0, static_cast<off_t>(self->map_size_), POSIX_FADV_SEQUENTIAL);

    const auto t_after_open = std::chrono::steady_clock::now();

    // pread until the requested range is fully in `dst`. A short read is normal
    // on large requests and is NOT an error; treating one as complete is how a
    // silently truncated tensor reaches a forward pass.
    // Both knobs are INI-backed: [defaults] safetensors_read_chunk_mib and
    // safetensors_read_threads, carried here through runtime_tuning() because
    // this module cannot reach the config object. threads = 1 restores the
    // old single-reader behaviour, so the change is revertible without a
    // rebuild. Chunk is floored at 1 MiB and threads clamped to [1, 64] so a
    // typo in the INI cannot produce a pathological read pattern.
    // Clamped at BOTH ends so the comment above is actually true: an absurd
    // chunk would collapse nchunks to 1 and silently disable the parallelism
    // the operator was trying to tune.
    const std::size_t kReadChunk =
        static_cast<std::size_t>(std::clamp(runtime_tuning().safetensors_read_chunk_mib, 1, 256))
        << 20;
    const unsigned kReadThreads =
        static_cast<unsigned>(std::clamp(runtime_tuning().safetensors_read_threads, 1, 64));
    // Below this, thread setup costs more than it saves (the 8-byte header
    // length and the JSON header both come through here).
    const std::size_t kParallelMin = kReadChunk * 2;

    // ONE CHUNK PER RECORD, N READERS.
    //
    // A single reader cannot keep the device queue deep: it issues one
    // request, waits, copies, issues the next — so the drive idles through
    // every copy and we idle through every seek. Neither a bigger pread nor a
    // readahead hint fixes that, because both still leave ONE request in
    // flight from this process's point of view. N threads reading disjoint
    // chunks keep N requests outstanding, which is what actually saturates
    // the device.
    //
    // CHUNK SIZE IS THE MINOR VARIABLE — do not tune it expecting much. An
    // earlier version of this comment claimed 16 MiB "is the ZFS recordsize on
    // the model datasets", which is false: every model dataset in the fleet is
    // recordsize=1M (glucose rpool/makefox/models, sucrose the same, maltose's
    // models live on rpool/home, and lactose is ext4). Measured on glucose
    // against a 6.85 GiB checkpoint, 8 threads at 16 MiB and at 1 MiB were
    // 1.47 s and 1.66 s, while ONE thread at 16 MiB was 6.79 s — the depth is
    // what matters, not the request size.
    //
    // This does NOT replace the POSIX_FADV_SEQUENTIAL hint at open, which sets
    // the readahead policy; the parallelism drives the depth.
    //
    // CACHING DIFFERS PER HOST, so the real-world win does too: glucose sets
    // primarycache=metadata (data never enters ARC, so every read is a device
    // read and the 4.6x above is the honest figure), while maltose and sucrose
    // are primarycache=all and lactose is ext4 — there a warm file may come
    // from cache and this path is not on the critical route at all.
    //
    // pread is positional and carries no shared file offset, so concurrent
    // readers on one fd need no locking. Work is claimed from an atomic
    // counter rather than pre-partitioned, so a slow chunk cannot leave one
    // thread finishing alone. Every piece of state here is local to the call,
    // so N files loading at once is safe by construction.
    //
    // WHAT A PERMIT NOW MEANS — read this before "fixing" the arithmetic.
    // Concurrent file opens are bounded by [caches] max_parallel_loads, whose
    // own header warns that past 3-4 concurrent streams "ARC churn and
    // queue-depth interactions degrade per-load latency sharply and starve
    // other workloads on the same pool (mariadb, logs, scheduler IO)". That
    // limit counts LOADERS, and a loader used to be one stream. It is now
    // `safetensors_read_threads` streams, so the real figure is
    // max_parallel_loads x threads: 4 x 8 = 32 on maltose, 2 x 8 = 16 on
    // glucose and sucrose.
    //
    // That multiplication was raised with the owner on 2026-09-06 and
    // ACCEPTED for maltose ("32 streams will be fine on this machine",
    // hardware being redesigned around it). It is deliberate, not an
    // oversight. If a pool ever cannot sustain it the lever is
    // safetensors_read_threads (or max_parallel_loads), and the structural
    // answer would be one process-wide semaphore over total reader threads so
    // the two knobs stop multiplying — deliberately NOT built, because it
    // would trade a fast single cold load for a bound nobody needs yet.
    const auto read_exact = [&](void* dst, std::size_t n, off_t off) {
        // DISK phase (io_meter): this is the only place a safetensors data
        // section is actually read, so it is the honest measure of what the
        // filesystem costs a cold load — the thing that makes a slow-disk box
        // depend on its host pool.
        IoScope _io(IoPhase::Disk, static_cast<std::uint64_t>(n));
        const auto t_read0 = std::chrono::steady_clock::now();
        unsigned used_threads = 1;
        auto* base = static_cast<std::byte*>(dst);

        // One chunk at a time, claimed by whichever thread is free. Returns
        // the first error seen; a short read is normal and simply loops.
        const std::size_t nchunks = (n + kReadChunk - 1) / kReadChunk;
        std::atomic<std::size_t> next{0};
        std::mutex               err_mu;
        std::exception_ptr       first_err;

        const auto worker = [&]() {
            for (;;) {
                const std::size_t c = next.fetch_add(1, std::memory_order_relaxed);
                if (c >= nchunks) return;
                {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (first_err) return;   // someone failed; stop early
                }
                const std::size_t begin = c * kReadChunk;
                const std::size_t want  = std::min(kReadChunk, n - begin);
                std::size_t done = 0;
                try {
                    while (done < want) {
                        const ssize_t got = ::pread(fd, base + begin + done,
                                                    want - done,
                                                    off + static_cast<off_t>(begin + done));
                        if (got < 0) {
                            if (errno == EINTR) continue;
                            throw_model_file_error(errno, path, "pread");
                        }
                        if (got == 0)
                            throw_model_file_changed(path, "unexpected EOF reading " + path.string());
                        done += static_cast<std::size_t>(got);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                    return;
                }
            }
        };

        if (n < kParallelMin || nchunks <= 1 || kReadThreads <= 1) {
            worker();                      // small read: no threads at all
        } else {
            const unsigned nthreads =
                static_cast<unsigned>(std::min<std::size_t>(kReadThreads, nchunks));
            std::vector<std::thread> ts;
            ts.reserve(nthreads - 1);
            // JOIN WHATEVER WE MANAGED TO SPAWN, on every exit.
            //
            // std::thread's constructor throws std::system_error when
            // pthread_create fails (EAGAIN at RLIMIT_NPROC, a cgroup TasksMax,
            // or pid_max). Without this guard, unwinding would destroy `ts`
            // with successfully-created threads still in it, and ~thread() on a
            // JOINABLE thread is std::terminate — a thread-limit hiccup during
            // one model load would kill the daemon and every job on the box.
            // Not hypothetical here: a loader permit is now N OS threads, so
            // maltose runs up to 4 x 8 = 32 readers at once on top of every
            // lane, prefetch and scheduler thread.
            struct JoinAll {
                std::vector<std::thread>& v;
                ~JoinAll() { for (auto& t : v) if (t.joinable()) t.join(); }
            } _join_all{ts};
            try {
                // This thread is one of the readers, so only nthreads-1 spawn.
                for (unsigned t = 1; t < nthreads; ++t) ts.emplace_back(worker);
            } catch (const std::system_error& e) {
                // Could not get every thread we wanted. The ones we did get are
                // already draining the chunk queue and this thread joins them
                // below; fewer readers is slower, never wrong. Deliberately not
                // fatal — the point is that a thread ceiling degrades the read
                // instead of ending the process.
                spdlog::warn("[safetensors] could only start {} of {} reader thread(s) "
                             "({}) — reading with fewer", ts.size() + 1, nthreads, e.what());
            }
            used_threads = static_cast<unsigned>(ts.size()) + 1;   // + this thread
            worker();
            // ~JoinAll joins here, before the rethrow below.
        }
        if (first_err) std::rethrow_exception(first_err);

        // EVERY DISK READ SAYS WHAT IT TOUCHED, HOW LONG IT TOOK, AND HOW FAST.
        //
        // The [io] line is a process-wide cumulative total, which answers "is
        // disk the bottleneck" but not "which file was slow, and when". A
        // per-read line makes a single bad load attributable to a file and a
        // moment instead of an average — and on a box whose disks are the
        // known constraint, that is the number to watch.
        //
        // The two header reads (an 8-byte length and the JSON) are logged too,
        // deliberately: they are real reads, they show the per-open seek cost,
        // and if one is ever slow that is worth seeing rather than hiding
        // under a size threshold.
        {
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_read0).count();
            const double mib = static_cast<double>(n) / (1024.0 * 1024.0);
            spdlog::info("[disk] {} read {:.2f} MiB @off {} in {:.1f} ms "
                         "({:.0f} MiB/s, {} thread(s) x {} MiB)",
                         path.filename().string(), mib,
                         static_cast<long long>(off), ms,
                         ms > 0.0 ? mib / (ms / 1000.0) : 0.0,
                         used_threads, kReadChunk >> 20);
        }
    };

    auto parsed = read_safetensors_metadata(self->map_size_, read_exact);
    const std::size_t header_len = parsed.bytes;
    self->header_bytes_ = header_len;
    auto& header = parsed.header;

    const auto t_after_header = std::chrono::steady_clock::now();

    // THE DATA SECTION, IN FULL, IN RAM WE OWN, BEFORE ANYONE READS A TENSOR.
    // Every TensorEntry::data below points in here, so once this returns the
    // file is finished with -- materialize(), materialize_ready() and the
    // block-streamers all read RAM, never a page fault, never the disk.
    const std::size_t data_section_bytes =
        self->map_size_ - 8 - static_cast<std::size_t>(header_len);
    // Validate the complete index before allocating or reading tensor storage.
    // Unordered-map references survive rehash, so offsets can retain entries.
    std::vector<std::pair<TensorEntry*, std::size_t>> offsets;
    offsets.reserve(header.size());
    self->index_.reserve(header.size());
    for (auto it = header.begin(); it != header.end(); ++it) {
        const std::string& key = it.key();

        if (key == "__metadata__") {
            if (it.value().is_object()) {
                for (auto m = it.value().begin(); m != it.value().end(); ++m) {
                    if (m.value().is_string()) {
                        self->metadata_.emplace(m.key(), m.value().get<std::string>());
                    }
                }
            }
            continue;
        }

        const auto& v = it.value();
        if (!v.contains("dtype") || !v.contains("shape") || !v.contains("data_offsets")) {
            throw JobFailure(ErrorReason::ModelUnusable, "safetensors entry missing required fields: " + key);
        }

        TensorEntry e;
        std::uint64_t start = 0, end = 0;
        try {
            e.dtype = v.at("dtype").get<std::string>();

            const auto& shape_json = v.at("shape");
            e.shape.reserve(shape_json.size());
            for (const auto& s : shape_json) {
                e.shape.push_back(s.get<int64_t>());
            }

            const auto& offs = v.at("data_offsets");
            if (!offs.is_array() || offs.size() != 2) {
                throw JobFailure(ErrorReason::ModelUnusable, "safetensors data_offsets malformed for: " + key);
            }
            start = offs[0].get<std::uint64_t>();
            end = offs[1].get<std::uint64_t>();
        } catch (const nlohmann::json::exception& error) {
            // (a field of the wrong JSON type: the file's content, as every other malformed header is)
            throw JobFailure(ErrorReason::ModelUnusable,
                             "safetensors entry '" + key + "' has a field of the wrong type: " + error.what());
        }
        if (end < start || end > data_section_bytes) {
            throw JobFailure(ErrorReason::ModelUnusable, "safetensors data_offsets out of range for: " + key);
        }

        // Header-only opens have NO data section, and a null-plus-offset
        // pointer that looks valid is exactly the kind of thing that gets
        // dereferenced later without anyone noticing. Keep it null so a
        // misuse faults immediately instead of reading garbage.
        e.data = nullptr;
        e.bytes = static_cast<std::size_t>(end - start);
        e.data_offset = static_cast<std::size_t>(start);

        // Cross-check: expected size from dtype × shape == declared range.
        const std::size_t elem_size = safetensors_dtype_size(e.dtype);
        std::size_t elem_count = 1;
        for (auto d : e.shape) {                       // audit: reject negative dims + guard overflow
            if (d < 0)
                throw JobFailure(ErrorReason::ModelUnusable, "safetensors: negative dim for " + key);
            const std::size_t ud = static_cast<std::size_t>(d);
            if (ud != 0 && elem_count > SIZE_MAX / ud)
                throw JobFailure(ErrorReason::ModelUnusable, "safetensors: shape product overflow for " + key);
            elem_count *= ud;
        }
        if (elem_size != 0 && elem_count != 0 && elem_count > SIZE_MAX / elem_size)
            throw JobFailure(ErrorReason::ModelUnusable, "safetensors: size product overflow for " + key);
        if (elem_size * elem_count != e.bytes) {
            throw JobFailure(ErrorReason::ModelUnusable,
                "safetensors size mismatch for " + key + ": header says " +
                std::to_string(e.bytes) + " bytes, dtype+shape implies " +
                std::to_string(elem_size * elem_count));
        }

        auto [stored, fresh] = self->index_.emplace(key, std::move(e));
        if (!fresh) throw JobFailure(ErrorReason::ModelUnusable, "duplicate safetensors tensor: " + key);
        if (prefixes == nullptr || std::any_of(prefixes->begin(), prefixes->end(),
                [&](const std::string& prefix) { return key.starts_with(prefix); }))
            offsets.emplace_back(&stored->second, static_cast<std::size_t>(start));
    }

    struct ReadRange { std::size_t source, target, bytes; };
    std::vector<ReadRange> ranges;
    std::size_t storage_bytes = data_section_bytes;
    if (prefixes != nullptr) {
        // Coalesce adjacent selected tensors into sequential reads. Compact
        // only selected ranges; a VAE-only load cannot allocate a UNet-sized
        // buffer simply because both components occupy the same file.
        storage_bytes = 0;
        std::sort(offsets.begin(), offsets.end(), [](const auto& a, const auto& b) {
            return a.second < b.second;
        });
        // Bridge small gaps: one sequential read over a gap costs far less
        // than a second seek. A LoRA's .alpha scalars are 4 bytes each,
        // scattered between every layer -- read strictly per tensor, one
        // 600-layer LoRA was ~600 preads at ~10 ms on maltose's disks, 6 s
        // per LoRA per job (368k such reads in 10 min on 2026-09-21, 99% of
        // the burrow's disk time). Anything within a read chunk is bridged.
        for (auto& [entry, source] : offsets) {
            if (entry->bytes == 0) continue;
            if (ranges.empty() || source > ranges.back().source + ranges.back().bytes + kSelectedBridgeGap) {
                if (storage_bytes > SIZE_MAX - 63)
                    throw JobFailure(ErrorReason::ModelUnusable, "selected tensor storage alignment overflow");
                storage_bytes = (storage_bytes + 63) & ~std::size_t(63);
                ranges.push_back({source, storage_bytes, 0});
            }
            auto& range = ranges.back();
            const auto relative = source - range.source;
            const auto needed = relative + entry->bytes;
            range.bytes = std::max(range.bytes, needed);
            if (range.bytes > SIZE_MAX - range.target)
                throw JobFailure(ErrorReason::ModelUnusable, "selected tensor storage size overflow");
            storage_bytes = range.target + range.bytes;
            source = range.target + relative;
        }
    } else if (data_section_bytes != 0) {
        ranges.push_back({0, 0, data_section_bytes});
    }

    storage_bytes = HostWeightSlab::aligned_bytes(storage_bytes);
    self->planned_storage_bytes_ = storage_bytes;
    auto claim = read_data && before_read ? before_read(*self, storage_bytes) : nullptr;
    if (storage_bytes > 0 && read_data) {
        const numa::AllocSteer steer(storage_bytes);
        self->resident_owner_ = HostWeightSlab::make(storage_bytes, std::move(claim));
        if (!self->resident_owner_)
            throw JobFailure(ErrorReason::HostFull,
                             "cannot allocate declared safetensors storage for " + path.string());
        for (const auto& range : ranges) {
            read_exact(self->resident_owner_->data() + range.target,
                       range.bytes, static_cast<off_t>(8 + header_len + range.source));
            self->data_bytes_read_ += range.bytes;
        }
    }
    self->data_section_ = self->resident_owner_
        ? reinterpret_cast<const std::byte*>(self->resident_owner_->data()) : nullptr;
    if (self->data_section_ != nullptr)
        for (const auto& [entry, offset] : offsets)
            entry->data = entry->bytes ? self->data_section_ + offset : self->data_section_;
    // Header-only and empty data sections keep null pointers; no null-pointer
    // arithmetic is needed to describe their offsets.

    // DONE WITH THE FILE. Closed here rather than at scope exit so the handle is
    // not held across index construction below.
    if (descriptor_version_now(fd, path) != version || model_file_version_now(path) != version)
        throw_model_file_changed(path, "safetensors source changed while reading: " + path.string());
    ::close(fd);
    fd_closer.fd = -1;

    const auto t_after_data = std::chrono::steady_clock::now();
    {   // Phase breakdown for the open. These four timestamps had lost their log
        // line and sat unread (four -Wunused-but-set warnings that only surfaced
        // when this TU was next recompiled). Restored rather than deleted: which
        // phase dominates is the difference between a slow disk and a slow header
        // parse on a multi-GiB file, and that is exactly what gets asked when a
        // cold load is unexpectedly expensive.
        using ms = std::chrono::duration<double, std::milli>;
        const double read_ms = ms(t_after_data - t_after_header).count();
        spdlog::debug("safetensors[{}]: open={:.1f} ms header={:.1f} ms read={:.1f} ms "
                      "(total {:.1f} ms, {:.1f} MiB, {:.2f} GB/s)",
                      self->debug_name_,
                      ms(t_after_open   - t_start).count(),
                      ms(t_after_header - t_after_open).count(),
                      read_ms,
                      ms(t_after_data   - t_start).count(),
                      self->data_bytes_read_ / (1024.0 * 1024.0),
                      read_ms > 0.0 ? (self->data_bytes_read_ / 1e6) / read_ms : 0.0);
    }

    // Label the home node: the resident buffer + post-math tensors were first-
    // touched by this (the loading) thread, which for diffusion checkpoints is
    // a GpuRunner bound to its GPU's NUMA node. The scheduler reads this to keep
    // the model's work on its home node. -1 on single-node / unknown.
    self->home_node_ = numa::current_node();

    return self;
}

SafetensorsFile::~SafetensorsFile() = default;

std::vector<std::string> SafetensorsFile::keys() const {
    std::vector<std::string> out;
    out.reserve(index_.size());
    for (const auto& [k, _] : index_) out.push_back(k);
    return out;
}

std::size_t SafetensorsFile::sum_bytes_with_prefix(std::string_view prefix) const {
    std::size_t n = 0;
    for (const auto& [k, e] : index_)
        if (k.size() >= prefix.size() && k.compare(0, prefix.size(), prefix) == 0)
            n += e.bytes;
    return n;
}

std::optional<TensorEntry> SafetensorsFile::get(std::string_view key) const {
    auto it = index_.find(std::string(key));
    if (it == index_.end()) return std::nullopt;
    return it->second;
}

torch::Tensor SafetensorsFile::materialize(std::string_view key) {
    if (header_only_)
        throw std::logic_error("SafetensorsFile::materialize on a header-only open of " +
                               source_path_.string() + " (key " + std::string(key) + ")");
    auto it = index_.find(std::string(key));
    if (it == index_.end()) {
        throw JobFailure(ErrorReason::ModelUnusable, "safetensors key not found: " + std::string(key));
    }
    const TensorEntry& e = it->second;
    if (e.bytes != 0 && e.data == nullptr)
        throw std::logic_error("safetensors tensor was not selected for loading: " + std::string(key));

    auto options = torch::TensorOptions()
        .dtype(safetensors_dtype_to_torch(e.dtype))
        .device(torch::kCPU);

    // Views retain the actual storage and its allocation lease, independently
    // of the parsed header or any memoized converted tensors.
    auto owner = resident_owner_;
    return torch::from_blob(
        const_cast<std::byte*>(e.data),
        c10::IntArrayRef(e.shape),
        /*deleter=*/[owner](void*) { (void)owner; },
        options
    );
}

const torch::Tensor& SafetensorsFile::materialize_ready(std::string_view key,
                                                        c10::ScalarType dtype) {
    if (header_only_)
        throw std::logic_error("SafetensorsFile::materialize_ready on a header-only open of " +
                               source_path_.string() + " (key " + std::string(key) + ")");
    auto it = index_.find(std::string(key));
    if (it == index_.end()) {
        throw JobFailure(ErrorReason::ModelUnusable, "safetensors key not found: " + std::string(key));
    }
    const TensorEntry& e = it->second;
    if (e.bytes != 0 && e.data == nullptr)
        throw std::logic_error("safetensors tensor was not selected for loading: " + std::string(key));
    const std::string cache_key =
        std::string(key) + "@" + std::to_string(static_cast<int>(dtype));

    {
        std::lock_guard<std::mutex> lk(ready_mu_);
        auto cit = ready_.find(cache_key);
        if (cit != ready_.end()) return cit->second;
    }

    if (safetensors_dtype_to_torch(e.dtype) != dtype)
        throw std::logic_error("tensor conversion was not prepared before execution: " +
                               source_path_.string() + ":" + std::string(key));
    // An exact-dtype view has no physical allocation. Publish only its handle;
    // every actual conversion belongs to prepare_tensors on the CPU stage.
    auto ready = materialize(key);
    std::lock_guard lock(ready_mu_);
    return ready_.try_emplace(cache_key, std::move(ready)).first->second;
}

// ---- the file master reader ----

std::function<c10::ScalarType(const std::string&, c10::ScalarType)> floating_as(c10::ScalarType dtype) {
    return [dtype](const std::string&, c10::ScalarType stored) {
        return c10::isFloatingType(stored) ? dtype : stored;
    };
}

std::function<c10::ScalarType(const std::string&, c10::ScalarType)> every_as(c10::ScalarType dtype) {
    return [dtype](const std::string&, c10::ScalarType) { return dtype; };
}

namespace {
void hold(Weights& weights, SafetensorsFile& file, const std::string& name, torch::Tensor tensor) {
    weights.retain_storage(file.storage_for(tensor.const_data_ptr()));
    weights.insert(name, std::move(tensor));
}
}  // namespace

Weights master_from_file(SafetensorsFile& file, std::string label, std::string_view prefix, c10::ScalarType dtype,
                         const FileMasterRule& rule) {
    Weights weights(std::move(label), std::string(prefix), dtype, file.home_node());
    weights.set_storage_allocator(file.storage_allocator());
    for (const auto& key : file.keys()) {
        if (!key.starts_with(prefix)) continue;
        std::string name = key;
        if (rule.name) {
            auto named = rule.name(key);
            if (!named) continue;
            name = std::move(*named);
        }
        if (!rule.dtype) {
            hold(weights, file, name, file.materialize(key));
            continue;
        }
        const auto entry = file.get(key);
        if (!entry) throw std::logic_error("file master: " + key + " left its file's header");
        hold(weights, file, name, file.materialize_ready(key, rule.dtype(key, safetensors_dtype_to_torch(entry->dtype))));
    }
    weights.finalize();
    return weights;
}

void take_file_tensor(Weights& weights, SafetensorsFile& file, const std::string& name, const std::string& file_key,
                      c10::ScalarType dtype, const std::optional<std::vector<int64_t>>& shape) {
    if (shape) {
        const auto entry = file.get(file_key);
        if (!entry || entry->shape != *shape)
            throw JobFailure(ErrorReason::ModelUnusable, file.path().filename().string() + ": tensor " + file_key +
                                                         (entry ? " is of the wrong shape" : " is missing"));
    }
    hold(weights, file, name, file.materialize_ready(file_key, dtype));
}

Weights master_from_module(SafetensorsFile& file, const torch::nn::Module& module, std::string label,
                           c10::ScalarType dtype,
                           const std::function<c10::ScalarType(const std::string&, const torch::Tensor&)>& dtype_of,
                           bool buffers, const std::function<void(Weights&)>& more) {
    Weights weights(std::move(label), "", dtype, file.home_node());
    weights.set_storage_allocator(file.storage_allocator());
    const auto take = [&](const auto& named) {
        for (const auto& kv : named) {
            const auto& like = kv.value();
            if (!like.defined() || like.numel() == 0) continue;
            take_file_tensor(weights, file, kv.key(), kv.key(), dtype_of(kv.key(), like), like.sizes().vec());
        }
    };
    take(module.named_parameters(true));
    if (buffers) take(module.named_buffers(true));
    if (more) more(weights);
    weights.finalize();
    return weights;
}

}  // namespace foxburrow
