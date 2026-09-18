#pragma once

#include "foxburrow/safetensors.hpp"
#include "foxburrow/weights.hpp"

#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace foxburrow {

struct HostBlockTensor {
    std::string source_key;
    std::string weight_key;
    c10::ScalarType dtype = c10::kHalf;
};
// Immutable, single-source transform. The callback writes exact declared
// outputs and runs inside the shared funded CPU expression scope.
struct HostBlockTransform {
    struct Output {
        std::string weight_key;
        c10::ScalarType dtype;
        std::vector<std::int64_t> shape;
    };
    std::string identity, source_key;
    c10::ScalarType input_dtype = c10::kHalf;
    std::size_t scratch_bytes = 0;
    std::vector<Output> outputs;
    std::function<void(const torch::Tensor&, const std::vector<torch::Tensor>&)> apply;
};
struct HostBlockDescriptor {
    std::string name;
    std::vector<HostBlockTensor> tensors;
    std::vector<std::shared_ptr<const HostBlockTransform>> transforms{};
};

// Immutable source/version and exact converted block layouts. Construction is
// CPU preparation; consumers do not inspect files to acquire a block.
class HostBlockManifest {
public:
    struct Tensor {
        HostBlockTensor identity;
        std::vector<std::int64_t> shape;
        std::size_t offset = 0, bytes = 0;
        bool derived = false;
    };
    struct Transform {
        std::shared_ptr<const HostBlockTransform> operation;
        std::vector<std::int64_t> input_shape;
        std::vector<std::size_t> output_indices;
    };
    struct Block {
        std::string name;
        std::vector<Tensor> tensors;
        std::size_t bytes = 0;
        std::vector<Transform> transforms;
    };
    HostBlockManifest(std::string identity, std::filesystem::path source,
        std::shared_ptr<const SafetensorsFile> header,
        const std::vector<HostBlockDescriptor>& blocks);
    HostBlockManifest(std::string identity, const Weights& weights,
        const std::vector<HostBlockDescriptor>& blocks);
    const std::string& identity() const noexcept { return identity_; }
    const std::filesystem::path& source() const noexcept { return source_; }
    const std::shared_ptr<const SafetensorsFile>& header() const noexcept { return header_; }
    const std::vector<Block>& blocks() const noexcept { return blocks_; }
    std::size_t slot_bytes() const noexcept { return slot_bytes_; }
    std::size_t represented_bytes() const noexcept { return represented_bytes_; }
    bool needs_conversion() const noexcept { return needs_conversion_; }
    std::size_t minimum_window_bytes() const noexcept { return minimum_window_bytes_; }
    std::size_t input_bytes() const noexcept { return input_bytes_; }
    std::size_t scratch_bytes() const noexcept { return scratch_bytes_; }
    std::size_t funded_bytes(std::size_t slots, std::size_t window_bytes) const;
private:
    std::string identity_;
    std::filesystem::path source_;
    std::shared_ptr<const SafetensorsFile> header_;
    std::vector<Block> blocks_;
    std::size_t slot_bytes_ = 0, minimum_window_bytes_ = 0, represented_bytes_ = 0;
    bool needs_conversion_ = false;
    std::size_t input_bytes_ = 0, scratch_bytes_ = 0;
};

// Bounded scheduler-owned CPU preparation workers. Queue admission may wait;
// file reads and conversions only execute on these workers.
class HostBlockExecutor {
public:
    explicit HostBlockExecutor(std::size_t workers);
    ~HostBlockExecutor();
    HostBlockExecutor(const HostBlockExecutor&) = delete;
    HostBlockExecutor& operator=(const HostBlockExecutor&) = delete;
    void submit(std::function<void()> task);
    void stop();
private:
    struct State;
    std::unique_ptr<State> state_;
};

struct HostBlockLease {
    std::size_t block = 0;
    std::shared_ptr<const Weights> weights;
};

// One API for funded full residency and bounded CPU-prepared blocks. A copied
// tensor retains its rolling slot, even if its surrounding lease is destroyed.
// GPU consumers retain leases through their H2D completion fence.
class HostBlockSource {
public:
    using Allocate = std::function<std::shared_ptr<HostStorageClaim>(std::size_t)>;
    // Must enqueue onto a bounded CPU preparation executor, never inline on a
    // GPU lane. Source construction/admission happens before stage dispatch.
    using Submit = std::function<void(std::function<void()>)>;
    using AttemptAlive = std::function<bool()>;
    virtual ~HostBlockSource() = default;
    virtual const HostBlockManifest& manifest() const noexcept = 0;
    virtual std::future<HostBlockLease> request(std::size_t block) = 0;
    virtual void cancel() noexcept = 0;
    virtual void retain_after_failed_copy() noexcept = 0;
    virtual bool paged() const noexcept = 0;
    virtual std::shared_ptr<const Weights> resident_weights() const noexcept { return {}; }
    virtual std::size_t capacity() const noexcept = 0;
    virtual void for_each_host_alloc(const HostAllocationVisitor& visit) const = 0;

    static std::shared_ptr<HostBlockSource> resident(
        std::shared_ptr<const HostBlockManifest> manifest,
        std::shared_ptr<const Weights> weights);
    // Caller admits manifest.funded_bytes() atomically before invoking this
    // factory. Allocate splits that promise into physical storage claims.
    // Slots/window allocations all precede the first source read. No dynamic
    // expansion or per-block host admission occurs during GPU execution.
    static std::shared_ptr<HostBlockSource> bounded(
        std::shared_ptr<const HostBlockManifest> manifest, std::size_t slots,
        std::size_t conversion_window_bytes, const Allocate& allocate,
        Submit submit, AttemptAlive alive);
};

} // namespace foxburrow
