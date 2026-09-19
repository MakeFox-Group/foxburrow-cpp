# Context and retained-buffer accounting — September 19, 2026

The production process started September 18 at 19:40:04 logged two invalid
CUDA-context incidents, at 22:16:06 and 22:57:28, during host cache replacement.
Both stacks reached Arena::record_vacate_events_locked_ through cudaGetDevice.
A host preparation thread need not have a CUDA context; asking its runtime for
its device before establishing one produced CUDA_ERROR_INVALID_CONTEXT.

Both vacate fencing and deferred tensor release now use the existing
DeviceContextGuard. It obtains the owning primary context, queries the driver
with cuCtxGetCurrent, pushes when needed, and restores the original context
stack on scope exit. Failure still degrades the fence or quarantines storage;
it does not authorize reuse without completion proof. NVIDIA documents that
[cuCtxGetCurrent succeeds with a null result when no context is current](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__CTX.html).

The remaining boundary reports counted live stage outputs as unexpected
residuals. Those tensors intentionally survive until downstream consumers
finish. StageBus publication now records that lifetime in the arena's existing
live-allocation index, using the storage base so tensor views are handled.
Registered graph publication classifies its static IO the same way. Publication
markers are cleared when pool storage is reused and disappear on release.
No physical charge, execution commitment, DataPtr ownership, completion fence,
or reclamation rule changes. Expected retention is reported separately through
fb-retained; unexplained live transients still trigger fb-band warnings.

## Validation status

Implementation committed as 2922f453. Build and real-daemon replay pending.
The planned replay combines H3, ordinary and long LTX, SDXL hires, and host
cache-map churn. Local actual-worker integration additionally checks tags and
stale/current cancellation. Production bot deployment remains unchanged.
The original production INI is preserved.
