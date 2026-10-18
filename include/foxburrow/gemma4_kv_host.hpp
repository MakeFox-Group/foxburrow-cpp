#pragma once

// The CPU KV tier of the Gemma 4 engine (LLM_DESIGN §5.4): the warm pages the
// card's prefix cache lets go, kept in RAM so a conversation that comes back
// after its pages left the card is copied back over PCIe instead of read
// again (a 30K prompt: about 500 MB, tens of milliseconds, against seconds).
//
// RAM. Pages are written back in segments of up to kSegmentPages, each an
// ordinary host-only master in the burrow's host memory domain (pool type
// `llm-kv`): sized as a retention preference, pageable, dropped like any
// cache when accepted work needs the room (REQUIREMENTS 10). A segment that
// leaves tells the KV manager its pages are gone.
//
// Write-back. A warm page (a global page, a window a later turn resumes at)
// is copied out once, after its last holder lets go, by a thread of its own
// through the card's staging ring; its content is final by then, and a
// taker of the page waits for the copy (KvManager::copied).
//
// Restore. An admission that matched pages in RAM gives each a new page on
// the card; the engine thread copies them in (restore()) before it launches
// a prompt chunk, before any step can read them, after every decode step
// queued, and waits for the copy.

#include "foxburrow/gemma4_kv.hpp"

#include <ATen/cuda/CUDAEvent.h>
#include <torch/torch.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>

namespace foxburrow::gemma4 {

class KvHostTier {
public:
    // `pool`: the engine's KV pool on the card (a page a row). Throws when
    // the burrow has no host pool for `llm-kv` pages.
    KvHostTier(KvManager& kv, const torch::Tensor& pool);
    ~KvHostTier();
    KvHostTier(const KvHostTier&) = delete;
    KvHostTier& operator=(const KvHostTier&) = delete;

    // The engine thread: every page admissions took from RAM copied onto the
    // card once `after` has passed (the decode steps queued: a page given
    // for one may be one a step in flight still reads), waited for; the
    // pages then cached as any other.
    void restore(at::cuda::CUDAEvent& after);

    // Shared with the segments, which outlive the tier in the host pool.
    struct Shared;

private:
    KvManager& kv_;
    torch::Tensor pool_;
    int device_ = 0;
    std::size_t page_bytes_ = 0;
    std::shared_ptr<Shared> shared_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stopping_ = false;
    std::thread writer_;
    void write_back();
};

}  // namespace foxburrow::gemma4
