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

- Complete convolution geometry enumeration for every family against the new
  managed planning/execution boundary described below.
- Complete ordinary BLAS persistent-workspace sharing and enumerate native
  NVFP4 M/N/K geometry in every relevant stage declaration.
- Complete graph private-pool/static-I/O resource declarations and sharing.
- Resolve opaque NVENC session/internal allocations. Input surfaces are explicit
  physical charges; their byte count does not include driver-owned session data.
- Audit general shared-module event destruction against the new device gate;
  its existing park/probe path still has an allocation-dependent quarantine.
- Build the accumulated implementation, then prove cancellation, retry, graph
  reuse, transfers and concurrent operation through the real local workload.

## Managed convolution plans

The new convolution_plan interface accepts payload-free geometry, dtype and
storage strides. It builds a cuDNN operation graph, filters engine numerical
properties, finalizes a fitting executable and queries that executable's actual
workspace size before allocating outputs or scratch. The selected metadata is
shared across identical preparation requests and retained by stage plans.

Runtime CUDA convolution and transposed convolution use that same interface.
A complete stage declaration must contain each executed geometry. There is no
allocation-driven algorithm fallback. Each host execution thread gets a native
descriptor reconstructed from the selected plan serialization, since cuDNN does
not guarantee concurrent use of every execution-plan engine. Output allocation
ownership retains the executable metadata through actual stream completion;
retirement uses the physical device's deferred driver gate.

The API contract was checked against the installed cuDNN 9.25 headers, NVIDIA's
[backend descriptor documentation](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html)
and the installed dependency revision's
[convolution implementation](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cudnn/Conv_v8.cpp).
This is source-level integration, not runtime validation. Geometry enumeration,
library compatibility, strict-plan coverage, selected-kernel correctness and
performance still need the real daemon build/workload gate.

Per-stage CPU source preparation now attaches typed PreparedHostStorage to its
target stage. The runner retains an independent owner until stream completion.
Cancellation clears the stage's reference; uncertain completion uses the source
bundle's preallocated self-retention field so failure cannot release RAM still
being read by H2D. A healthy retry keeps the preparation for its next attempt.

Native NVFP4 now has a payload-free prepare_linear interface. It selects and
validates a cuBLASLt algorithm before activation quantization, output or scratch
allocation, retains the exact algorithm in the stage plan, and allocates only
its queried workspace through the managed allocator. The previous borrowed
full-size per-stream Lt workspace and launch-time heuristic selection are
removed from this path. Complete stage declarations require the exact native
M/N/K and bias variant. Family enumeration and numerical/workload validation
remain required; no changed library call has been executed yet.
