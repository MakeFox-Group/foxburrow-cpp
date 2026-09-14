# Production readiness checklist

Owner requirements: [REQUIREMENTS.md](REQUIREMENTS.md).
Implementation history and evidence: [VRAM_REDESIGN.md](VRAM_REDESIGN.md).
Server access and operating boundaries: [OPERATIONS.md](OPERATIONS.md).

Status: September 13, 2026. Production readiness is NOT established. The current
redesign is unbuilt and untested. The last completed mixed workload passed
60 of 278 jobs and failed 218: 144 co-residency refusals, 23 cold_infeasible,
and 51 CUDA unknown errors. No new Xid occurred in that run; that does not
establish that the reported Xid 31 defect is resolved under the full workload.
The interrupted fifth run is not acceptance evidence.

Every checkbox is an open release gate. Some underlying mechanisms already
exist in source; an open gate does not mean the entire feature is absent.
Close gates with the commit and relevant runtime evidence. A commit/push is
continuity, not a stopping point or evidence of production readiness.

## Stage 1 — Complete the replacement mechanisms before testing

- [ ] **Exact stage resource plans.** Replace guessed family constants with
  actual component representation sizes, request geometry, temporary and output
  storage, graph preparation/replay needs, and measured variable library
  workspace. Cover every supported GPU stage and model family. Arrange a
  complete plan before execution instead of failing an underestimated plan
  after kernels have begun.
- [ ] **Physical allocation fit.** Complete the integration between stage
  commitments and actual VMM granule alignment, fragmentation and recarving.
  Concurrent allocations cannot spend the same capacity. Pending mappings,
  pending frees and quarantined storage remain charged until genuinely released.
- [ ] **Retained and shared storage.** Give same-card intermediates, reused
  graph pools and streaming rings explicit plan ownership and sharing credit.
  Separate existing storage from additional copies, including cross-card
  transfer destinations. Complete the allocation-generation review for slot
  reuse, representation changes and LoRA mutation.
- [ ] **Library and helper ownership.** Account for persistent library
  workspaces, encoder-internal resources and allocations outside ordinary
  tensor paths. Propagate execution ownership through every allocating helper
  thread. Remove unaccounted allocation paths.
- [ ] **Host preparation peak plans.** Fund full-file readers, selected reads,
  conversions, transformed masters and LoRA bake peaks across all model
  families. Keep physical storage leases through failure and asynchronous use;
  prevent duplicate preparation and duplicate cross-pool charges.
- [ ] **Host capacity resolution.** Remove paths that proceed over the RAM
  budget after unsuccessful eviction. Arrange storage before allocation while
  retaining required masters and preserving useful residency.
- [ ] **Preparation off GPU lanes.** Move remaining non-SDXL registry/hash,
  checkpoint, LoRA and master-preparation work onto bounded CPU preparation
  stages. Share each winning producer across consumers and GPUs.
- [ ] **Resident, streamed and tiled choices.** Complete common execution
  plans for supported operations. At commitment, compare resident/untiled work
  with the eviction and reload it requires against streaming/tiling costs,
  including repeated H2D and competing demand. Preserve requested semantics.
- [ ] **Guaranteed admission progress.** Resolve live retirement fences,
  competing claims and idle residency with bounded, effective actions. Remove
  refusal/requeue cycles, hidden capacity waits and starvation. Warm caches
  cannot permanently prevent otherwise supported work from running.
- [ ] **Concurrent lifetime correctness.** Complete cancellation, retry,
  transfer, graph replay, model mutation and completion-publication review.
  Old attempts cannot publish into new ones; tensor destruction cannot release
  storage still used by CUDA. Handle graph cleanup versus device abandonment
  through the same device lifetime protection as other driver resources.
- [ ] **Placement and concurrency policy.** Finish the audit of every stage
  dispatch and recovery path for independent GPU placement, exact resident
  preference, GPU/model/engine/stage prohibitions, family limits and urgency.
  Preserve safe simultaneous stages on the 5090 and across both local cards.
- [ ] **Telemetry, settings and removal.** Expose actual preparation, H2D,
  D2D, allocation, synchronization and compute costs, plus ownership and
  release failures. Keep controls in INI/API/WS. Remove superseded code and
  compatibility paths; update continuation documentation to the final design.

## Stage 2 — Build and integrate the completed batch locally

- [ ] **Build the current daemon.** Resolve compile, link and integration
  errors across the accumulated replacement. Do not start the previous binary
  as if it contained the current source. Preserve project build requirements.
- [ ] **Restore the local service deliberately.** Use the newly built binary
  and reviewed local INI, retain local test isolation, and keep automatic
  restart disabled during diagnosis. Establish usable startup and shutdown
  before sustained workloads.

## Stage 3 — Prove the real daemon locally

- [ ] **Eliminate the failed-workload baseline.** Drive the complete 278-job
  manifest through the production API/WS using real models and GPUs. Resolve
  the 144 co-residency refusals, 23 cold-infeasible failures and 51 CUDA unknown
  errors; an eventual retry success does not erase an internal failure.
- [ ] **GPU correctness and output integrity.** Confirm no Xid/MMU faults,
  CUDA unknown errors, NaNs, corrupt/black outputs or missing work. Exercise
  the previously implicated NVFP4 paths on both cards. Verify requested model,
  precision, dimensions, images, video and audio semantics.
- [ ] **Required workload coverage.** Exercise parallel stages on one card,
  both cards together, mixed families, repeated cold/warm switches, LoRA
  variants, cross-card handoffs, and resident/streamed and tiled/untiled plans.
  Check placement restrictions and preference behavior from actual traces.
- [ ] **Cancellation and recovery.** Exercise cancellation during loading,
  transfers, compute and encoding; attempt replacement; safe local shutdown
  and restart; and applicable controlled recovery. Confirm no premature reuse,
  stale publication, leaked claims, stranded pins or restart loops.
- [ ] **Sustained pressure and efficiency.** Run long enough and with enough
  workload variation to expose retained RAM/VRAM growth, graph/stream leaks,
  deadlocks, starvation and repeated recovery. Record completed jobs, latency,
  useful throughput, model reloads and H2D. Unnecessary transfers and hidden
  serialization remain defects even when jobs finish.
- [ ] **Local bot integration.** Verify demand/preparation, job submission,
  progress and timing rows, cancellation, errors and final results through
  the actual local bot/burrow protocol. Retain manifests and scoped logs.

## Stage 4 — Release the proven revision

- [ ] **Publish release evidence.** Commit and push the final source,
  configuration requirements, workload results and operating instructions.
  Identify the exact revision and unresolved limitations; no known blocker
  above may be represented as complete without evidence.
- [ ] **Production rollout authorization.** Obtain specific owner permission
  before modifying or restarting any remote machine. Deploy the locally proven
  revision within that authorization and verify service health and real work.
  Existing remote read access does not authorize deployment.

No build or workload run is authorized by this document itself. Follow the
owner's current instruction to finish the substantial implementation batch first.
