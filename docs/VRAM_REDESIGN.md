# VRAM execution redesign

Status: transaction replacement in progress, 2026-09-13. Not built or tested
yet. Requirements are in REQUIREMENTS.md; access and restrictions are in
OPERATIONS.md. Remote systems remain read-only. All execution tests run locally
after substantial change batches. Remove superseded implementations and
compatibility paths when replacing mechanisms.

## Verified evidence

Production queue_stages records for jobs 32287446, 32287508, and 32287513 were
read through indexed queue_id predicates with five-second statement limits.

| Job | Stage | Reported duration | Load overlay | VRAM-wait overlay |
| --- | --- | --- | --- | --- |
| 32287446 | text encode | 5168 ms | 1207 ms | 4900 ms |
| 32287446 | final tiled VAE decode | 31293 ms | 88 ms | 7600 ms |
| 32287508 | text encode | 5281 ms | 1047 ms | 4800 ms |
| 32287513 | text encode | 7275 ms | 1615 ms | 6400 ms |
| 32287513 | tiled VAE decode | 21109 ms | 133 ms | 8906 ms |

The runner computes the reported duration as wall minus component loading.
It includes allocator blocking. VRAM-wait spans can overlap loading, so simply
subtracting that overlay would not establish actual compute duration.

At 04:18, Maltose still emitted budget self-trims, watchdog fence-trims,
driver-free-triggered yields, and failed MemCreate calls. A sampled budget
self-trim occurrence counter on device 0 exceeded 36.8 million. This is a
cumulative counter, not a measured rate.

The local burrow is already running after a 03:56 restart; its current state
must not be described as the earlier dead 5090 context. Local logs show
repeated hot-resident eviction vetoes while tiled VAE stages run, plus periodic
fence-trims. No restart has been performed during this investigation.

## Source findings and reading progress

- `src/gpu_runner.cpp`, timing publication: wall minus load is labelled
  compute; allocator waits remain inside it. Co-residency is correctly treated
  as an overlay, not evidence of lost GPU execution time.
- `src/stage.cpp`, timing context: the introductory VRAM-wait comment still
  claims waits are billed out of compute, contradicting the runner.
- `src/gpu.cpp`, watchdog: comments claim driver-free is telemetry only, but
  subsequent branches trim and yield memory based on cudaMemGetInfo.
- `src/vmm_space.cpp`, placement: the nominal mapped-only pass accepts
  partially unmapped candidates, considers only four candidates per bucket,
  and can choose one before considering a completely mapped larger block.
- `src/vmm_space.cpp`, allocation: selecting committing/draining granules
  triggers fixed 100 ms waits whose predicate is always false, so completion
  notifications cannot end the wait. Retry windows are released physically
  between funding attempts and may be harvested, leading to refunds and
  repeated reclamation. These mechanisms need replacement, not timer tuning.

Read directly so far: the full vmm_space.cpp allocation, release, harvest,
fencing, capture and driver-recovery implementation; most of vmm_space.hpp;
vmm_driver.cpp; stage.cpp lines 1-220; gpu_runner.cpp timing publication;
gpu.cpp eviction hook and watchdog; cuda_arena.cpp transient allocation,
admission calculations and vacate event recording; testset driver and part of
the external WebSocket client and vmm_check. Continue reading arena resident
ownership and scheduler placement before changing their contracts.
Existing guards protect real async lifetimes; deleting control loops must not
discard those guarantees.

## Implementation checkpoint

Replaced virtual-address placement and the entire allocation ladder with an
allocation transaction. It retains all backing references, atomically claims
pool handles and fresh-byte reservations, harvests only the uncovered deficit,
and permits one eviction pass. Physical acquisition precedes mapping; a failed
create keeps acquired handles and seeks existing backing for the remainder.
Mapping failures unwind through the existing quarantine protection. Placement
searches fully mapped runs across size classes, including block interiors,
and skips granules being committed or drained. No timed allocation waits,
retry refunds, pool raids, or per-failure squeeze attacks remain in alloc().

Removed the obsolete stash ledger, allocation wait channels, and whole-vacancy
harvest option. Transaction references protect the selected window throughout
reclamation; all fresh creates have a reservation before touching the driver.
Added mapped-interior/larger-block reuse and real concurrent GPU byte-integrity
coverage, corrected the standalone test's per-thread device selection, and
replaced fence assertions that contradicted the actual async ownership contract.
The outer arena/scheduler retry paths and telemetry-
driven watchdog policies still need replacement; this is not system completion.

Replaced the testset harness with a self-contained INI-configured WebSocket
claim client. It accounts for every selected job, checks request/epoch/result
identity and payload size, acknowledges delivered results, and saves a scoped
daemon log with tripwire matches. Accepted execution failures are failures,
not retried successes. Test execution has not started at this checkpoint.

## Next work

Finish reading memory ownership and recovery end to end. Capture bounded
historical log windows for the cited failures. Inspect production-shaped test
tool behavior. Design one coherent allocation/placement/reclamation model
against the owner requirements, implement a substantial replacement batch,
then build and validate locally. Keep this document current with actual
progress and evidence; source inspection is not runtime validation.
