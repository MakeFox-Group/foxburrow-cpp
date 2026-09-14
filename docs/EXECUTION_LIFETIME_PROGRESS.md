# Execution lifetime implementation

Checkpoint 2026-09-13. Source changes only; no build or workload has run. The
production-readiness checklist remains open until its stated evidence exists.

Implemented in this batch:

- Graph creation and retirement use the physical arena's driver claim. Capture,
  synchronization and replay hold its reentrant device-abandonment claim.
  Sessions and streams retire through the arena's preallocated deferred queue;
  failed graph or stream release preserves ownership and poisons the device.
- A deferred warmed graph can be adopted by another execution lane. Active
  capture remains within one capture-stream callback, which closes it before
  returning or unwinding. The replaced global graph and stream queues are gone.
- StageBus performs CUDA operations and resource destruction outside its mutex.
  Consumers require an already published dependency instead of waiting ten
  minutes on a GPU lane. Publication generations restrict failed-copy rollback
  to the actual source publication; cancellation cannot recreate a removed slot.
- Input snapshots retain actual tensors for admission without consuming them.
  Retry-cache entries override the bus snapshot. Cache nodes are allocated
  before consuming an input, avoiding loss if a later hash-map insertion fails.
- Same-card retry inputs register the new consumer stream. Transfer failure
  waits both participating streams while owning source, contiguous scratch and
  destination, marking uncertain completion before those owners unwind.
- Retry publication moves after the previous runner's completion barrier,
  resource-claim release and lane readiness. The same Stage can no longer become
  Ready while its previous executor still unwinds. Observer failure cannot
  discard a prepared final result before WorkQueue installs it.
- Runners install the selected resource plan. Owned task groups and joined
  helper pools propagate both immutable execution identity and that plan.
  Partial helper-thread creation joins launched workers before destroying their
  shared state.
- Encoder initialization, submission and completion use the same physical
  device-abandonment protection as deferred teardown.

Remaining implementation in this area:

- Provide pre-execution convolution algorithm/workspace plans. The existing
  cuDNN cacheInfo ceiling does not establish a selected operation's bound.
- Expose actual persistent BLAS workspace allocation identities and selected
  native NVFP4 algorithm workspace requirements to resource planning.
- Complete graph private-pool/static-I/O resource declarations and sharing.
- Resolve opaque NVENC session/internal allocations. Input surfaces are explicit
  physical charges; their byte count does not include driver-owned session data.
- Audit general shared-module event destruction against the new device gate;
  its existing park/probe path still has an allocation-dependent quarantine.
- Build the accumulated implementation, then prove cancellation, retry, graph
  reuse, transfers and concurrent operation through the real local workload.
