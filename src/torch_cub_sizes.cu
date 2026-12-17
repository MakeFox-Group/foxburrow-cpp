// CUB temp-storage sizes as LibTorch's own kernels ask for them. Compiled against the CCCL of the CUDA toolkit
// LibTorch was built with (its build-version's +cuXYZ; CMakeLists.txt puts that toolkit's include/cccl first
// for this file alone): a CUB dispatch's tile sizes, and so its temp storage, are tuned per CCCL release and
// architecture, so the engine's newer CCCL could size another block than LibTorch allocates (design B12
// audit). Nothing else is compiled here, so no other header sees that CCCL.
#include "foxburrow/plan_access.hpp"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/device/device_scan.cuh>
#include <cub/version.cuh>
#include <cuda/iterator>
#include <cuda/std/functional>

#include <cstdint>
#include <limits>
#include <stdexcept>

static_assert(CUB_VERSION == FB_TORCH_CUB_VERSION,
              "torch_cub_sizes.cu found another CUB than LibTorch's toolkit's (include order changed?)");

namespace fb {
// cub::DeviceScan::InclusiveSumByKey's temp storage over `items` uint32 keys and values: what PyTorch's mbtopk
// scans withinKCounts and kthCounts with (at::cuda::cub::inclusive_sum_by_key, CUB_WRAPPER: the size query,
// then a caching-allocator block). Asked of CUB itself on the card (its dispatch tunes per architecture). The
// keys there are a transform of a counting iterator; the storage depends only on the value types and count.
// (prepare_use caches the answer per geometry and card.)
std::size_t topk_scan_storage_bytes(std::int64_t items, int cuda_index) {
    if (items <= 0) return 0;
    // (PyTorch's own limit for the scan's int count: a launch past it is refused there too)
    if (items > std::numeric_limits<int>::max()) throw std::invalid_argument("topk scan: more than INT_MAX items");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(cuda_index));
    std::size_t bytes = 0;
    C10_CUDA_CHECK(cub::DeviceScan::InclusiveSumByKey(nullptr, bytes, ::cuda::counting_iterator<std::uint32_t>(0),
        static_cast<const std::uint32_t*>(nullptr), static_cast<std::uint32_t*>(nullptr), static_cast<int>(items),
        ::cuda::std::equal_to<>(), cudaStream_t{}));
    return bytes;
}
}  // namespace fb
