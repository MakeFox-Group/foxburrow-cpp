// vmm_driver.hpp — the CUDA driver's virtual-memory-management entry points,
// resolved once at runtime.
//
// Same discipline as video_encoder.cpp and for the same reason: we need the
// driver API but must not put -lcuda on the link line (build hosts may only
// have the stub). libtorch_cuda already pulls libcuda.so.1 into the process,
// so RTLD_DEFAULT normally finds everything; dlopen("libcuda.so.1") is the
// fallback. The VMM entry points (CUDA 10.2+) are unversioned in libcuda —
// there are no _v2 twins to trip over, unlike cuMemAllocPitch.
//
// MEASURED on this fleet (2026-08-25, driver 595.71.05, open kernel module):
//   granularity min == recommended == 2 MiB on Ada (4070) and Blackwell (5090)
//   cuMemAddressReserve of 64 GiB VA: 0.013-4.6 ms, works on 12 & 32 GiB cards
//   fresh commit (create+map+setaccess) per 2 MiB granule: 0.043-0.071 ms
//   pooled remap (existing handle, new VA): 0.023-0.025 ms per granule
//   unmap: ~0.025 ms per granule
//   kernels + cudaMemcpy on mapped VA: verified byte-for-byte
//   commits while another stream runs a kernel: no perturbation observed
// (tools/vmm_probe grew from the scratch probe that produced these numbers.)

#pragma once

#include <cuda.h>

#include <cstddef>
#include <string>

namespace fb::vmm {

// Every pointer below is resolved by init(). ok() answers whether ALL of them
// resolved — the VMM arena refuses to engage on a partial table rather than
// finding out mid-carve which symbol was missing.
struct Api {
    CUresult (*GetErrorString)(CUresult, const char**) = nullptr;
    CUresult (*MemGetAllocationGranularity)(std::size_t*,
                                            const CUmemAllocationProp*,
                                            CUmemAllocationGranularity_flags) = nullptr;
    CUresult (*MemAddressReserve)(CUdeviceptr*, std::size_t, std::size_t,
                                  CUdeviceptr, unsigned long long) = nullptr;
    CUresult (*MemAddressFree)(CUdeviceptr, std::size_t) = nullptr;
    CUresult (*MemCreate)(CUmemGenericAllocationHandle*, std::size_t,
                          const CUmemAllocationProp*, unsigned long long) = nullptr;
    CUresult (*MemRelease)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (*MemMap)(CUdeviceptr, std::size_t, std::size_t,
                       CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (*MemUnmap)(CUdeviceptr, std::size_t) = nullptr;
    CUresult (*MemSetAccess)(CUdeviceptr, std::size_t, const CUmemAccessDesc*,
                             std::size_t) = nullptr;

    bool        ok  = false;
    std::string why;   // which symbol broke the table, for the startup log
};

// Resolve the table. Idempotent and thread-safe; the first caller pays the
// dlsym walk, everyone else reads the cached table.
const Api& api() noexcept;

// "VMM is usable on this process" — the table resolved AND a granularity
// query on `device` answers. Cached per device. The arena consults this once
// at carve time; a false here means the legacy path must be taken, loudly.
bool usable(int device) noexcept;

// The commit granularity for `device` (2 MiB on every card in this fleet,
// but ASKED, never assumed — the no-guessed-sizes rule applies to the
// driver's numbers too). 0 if usable() is false.
std::size_t granularity(int device) noexcept;

// cuGetErrorString convenience that never dereferences a null table.
std::string error_string(CUresult r);

}  // namespace fb::vmm
