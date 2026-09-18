# VRAM execution redesign

## September 18 canonical production acceptance

Fresh-daemon canonical run `6e8f9f652b5c45828b6c8b9fb4017003`
completed all 278 production-protocol jobs with valid outputs, zero scoped
tripwires and zero assertion failures. Its retained summary is
`logs/testset/6e8f9f652b5c45828b6c8b9fb4017003/summary.json`. This includes the
previously failing SDXL, LTX and Anima fixtures. The only suspicious scoped log
line was the nonterminal startup prewarm warning that the H3 model source had
reached execution before optional host preparation; no job used that failed
prewarm attempt and no CUDA, Xid, OOM, watchdog, streaming or declared-plan
excess followed it.

Focused pressure run `89c052a502dd48f6b9616f42e2a1533c` completed 83/83
jobs without a tripwire. It combined H3, two large LTX requests and 80 images.
One LTX attempt began on cuda:1, then its exact next-stage resource plan showed
that the 17.7 GiB VAE could execute only on cuda:0. The video drain migrated the
attempt immediately rather than waiting for the watchdog or retaining an
infeasible home-card choice. The scheduler now evaluates every next-ready-stage
alternative against the physical arena when selecting a video drain target.

Anima resident run `d58d9cc137f142ff841f05db7449b3b0` and forced-streamed
run `21cc571d71024c9ea3dd0a5af1f4a1a2` each completed 8/8. Every paired
decoded output was pixel-identical, stream sessions balanced, and the maximum
simultaneous private session count was one. Regression run
`dc80cbc427f44d5fa96eb76c14e89cf3` completed 4/4 after resident DiT plans
were corrected to count registered buffers as well as parameters; the former
plan was exactly 8 MiB short during host restoration.

Two other exact-accounting corrections were covered before the canonical run.
Stage workspace totals now retain library workspace when reusable workspace is
also present; SDXL regression `ae9e1d2b17004d56b117c1a256b7cb1f` passed 4/4
after the former 256 MiB VAE underclaim was removed. Host-pool workers establish
the selected CUDA primary context before diagnostic device guards, eliminating
invalid-context failures from CUDA-naive threads. Cancellation and replacement
run `d33d74da564d41e39804150c7af3e199` completed with balanced reservations,
no stale publication and successful following work. The actual local C# bot
roundtrip `20260918-030229-7073412` persisted generation and GPU-stage timings
and exercised current/stale cancellation behavior.

The authoritative local INI now carries the proven RTX 5090 cohort values
`batch_window_ms=10` and `batch_max=4`; other card sections retain their prior
batch settings. Its checksum after this intentional change is
`8d105591ee3de6fcd3f6b6d51a3f87f3f1700a9d533d55e99365039f4b914f8b`.
The loopback daemon was stopped cleanly after acceptance. The system service
remains inactive/dead with `Restart=no`; remote deployment still requires the
owner's specific authorization.

## September 18 core production performance evidence

The production-shaped NVFP4 H3 run
`b443aac176a44de19f2ae04af3bb087c` completed 4/4 real API jobs. After its
declared cold warmup, fresh five-second requests measured 26.163, 29.372 and
29.486 seconds. Every H3 stage used cuda:0 (RTX 5090), the DiT plan was fully
resident (`streamed=false`), and the scoped log contained no CUDA-driver, Xid,
OOM, streaming or harness tripwire. The async exact-plan worker now establishes
the device primary context before entering runtime guards. Earlier complete
video evidence measured ten-second H3 at roughly 55--59 seconds and LTX at
8.797--9.928 seconds.

Mixed run `76149d8a4ec24fd0875b754fac6f0f2a` completed 6/6 requests with zero
tripwires. Its reservation intervals prove physical-card exclusion: the first
H3 released cuda:0 at 08:09:40.147 and the four-wide SDXL cohort acquired it at
08:09:40.416; the last SDXL member released it at 08:10:14.472 and the second
H3 acquired it at 08:10:14.527. SDXL text stages could use cuda:1 while video
owned cuda:0, but no H3 stage used the RTX 5080. The capacity diagnostic path
also establishes a primary context on previously CUDA-naive HTTP threads, so
pressure logging no longer produces invalid-context diagnostics.

Matched Sucrose-shaped 40-step SDXL run `fd09a94dfa82478984fa4ff5dfc5c6e7`
completed 12/12 at 3.694 seconds/image aggregate with four concurrent RTX 5090
lanes. This meets the owner's 2--5 second/image throughput requirement and
compares directly with the retained read-only Sucrose rows in
`docs/performance/SUCROSE_SDXL_CURRENT_20260918.tsv`. The canonical workload,
local bot integration, cancellation/replacement and focused pressure gates now
have passing evidence above. The broader universal redesign gates that remain
unproven are kept open in `CHECKLIST.txt`.

Status, September 13 at 07:15 CDT: the owner requires the sweeping redesign
to be approximately 98% implemented BEFORE any further testing. The fifth
mixed run was interrupted deliberately after three completed jobs; its active
claims were cancelled before stopping the local service. No further tests or
build/test cycles until the replacement mechanisms are substantially complete.
Current source uses unified stage dispatch, retained execution ownership,
allocator-owned execution commitments and shared SDXL host preparation. Next:
finish exact component/resource plans, physical granule accounting and shared
retained-storage plans, and move remaining preparation off GPU lanes. The staged
release gates are in [CHECKLIST.txt](../CHECKLIST.txt). The fourth complete mixed run remains the baseline: 60/278 passed,
218 failed. No new Xid occurred, but the system remains badly broken.
Keep Restart=no and loopback isolation. Remote hosts remain read-only.
Current owner instructions in REQUIREMENTS.md supersede older plans below.

September 17 restoration and acceptance update: atomic admission and submit are
now serialized under the queue admission lease and per-ID delivery lock. A
bounded retired-attempt fence prevents an old accepted epoch from replaying
after queue retention expires. Reconnect restores queued ownership and sends
the current status and retained terminal outbox immediately. GPU policy reload
rebuilds bans, preferences, model gates and limits, and the built-in physical
video limit remains one. Logical lane pins are mapped through their physical
card before opening and capacity decisions.

Draining now admits only the exact incumbent image attempt while rejecting new
image work. Video drain selection evaluates the next unfinished GPU stage with
current pin and policy eligibility. A dead runner retires its queued claims and
pending counts, remains unavailable through recovery, and wakes scheduling;
terminal completion and configuration reload do the same. These changes are in
commits `81817e63`, `40770107`, `6c84c7a1` and `e5077733`.

The consolidated 88-target build passed, including `check_no_bus_take`. A real
API H3 acceptance run passed at
`/tmp/foxburrow-h3-pair/e3573eeb08f24108a2a1c2d25376fb2a`: the warm 480x608,
121-frame, 24-fps job completed in 27.965 seconds. DiT took 23.962 seconds,
video VAE decode 3.814 seconds and encode 165 ms. It used the required RTX 5090,
held exactly one physical-card video reservation and performed no streaming H2D.
The text embedding cache hit allowed the text encoder stage to be skipped; the
DiT and both VAEs remained resident. This proves the warm five-second H3 gate,
not the ten-second, cancellation, recovery or sustained-pressure gates.

The real API SDXL acceptance run at
`/tmp/foxburrow-sdxl/7087ae55aeeb40f4accffcc10b4b902d` exercised all four
logical 5090 lanes and reached at least three simultaneous stage executions.
All four images completed on the required RTX 5090, but the 25.255-second span
was 6.314 seconds per image and fails the required two-to-five-second aggregate
target. Repeating with three image workers at
`/tmp/foxburrow-sdxl/7049bdb792534fdd8712714a661ee7e3` took 25.416 seconds,
or 6.354 seconds per image. The daemon reported software power-cap throttling,
and the reviewed original INI enables both FP8 NaN tracing and its additional
per-linear amax reductions. The settings were not altered. Administrative
restoration has source and build evidence, but production readiness remains
blocked on SDXL performance and the remaining real-protocol gates.

The subsequent administrative history sweep restored four additional control
plane guarantees in commits `af135d9d`, `cdd855b8`, `ab574d4b` and `13596bb9`.
REST and WebSocket now use one status and ownership snapshot; bot claims require
a stable ID and bounded real epoch; direct submissions cannot occupy the bot's
terminal outbox; and stale cache-map sequences cannot replace current host-cache
policy. Live GPU-policy reload holds queue admission while proving every
unfinished accepted GPU stage retains a legal lane under the complete new
stage, engine, model, pin and card policy. Offline cancellation derives current
Assigned and Running placement from WorkQueue and validates the exact Job owner
and current lane atomically, so an old card event cannot cancel migrated work or
a replacement attempt. The old post-video dwell fields were dead after the
card-state replacement and are now removed; the durable whole-job reservation,
queued-video drain and exact physical admission are the active mechanism.

The consolidated daemon rebuild passed after these changes. The focused
`job_lifetime_check --config tests/job_lifetime.ini` also passed, including
old-attempt cancellation, Assigned-before-Started offline visibility and
migration away from an old card. This proves the audited lifecycle cases. It
does not replace the still-open real API cancellation/recovery, sustained-load,
ten-second H3 and SDXL performance gates.

September 17 administrative restoration audit: commits `fdacdd89` and
`3a3bdf6e` removed durable whole-job/card policy while replacing the execution
mechanism. The current restoration keeps exact per-stage physical commitments
and restores the lost administrative guarantees on top of them: per-attempt
card reservations through DAG gaps, video/image exclusion, `video:1`, stable
queued-video drain ownership, video-first decomposition, policy-aware drain
selection, physical-card retry exclusion, accepted-but-unplaced backpressure,
and multi-lane truthful openings. Ordinary placement and the physical claim
both revalidate stage/model policy. The obsolete accept gate, planner shadow,
whole-job byte guesses, and tail dispatcher remain deleted.

The same audit found two removed performance paths. H3 exact text embeddings
are again cached by encoder content, prompt, and keyframe content with the INI
entry limit; a hit skips both encoder loading and execution without weakening
the required text-encoder unload before DiT. LTX graph execution now has an
explicitly funded plan alternative instead of being unreachable because every
plan declared zero graph storage. This source batch has not yet been built or
accepted through the real protocol. The measured performance blockers remain
the release gates in CHECKLIST.txt; in particular the prior warm LTX run chose
block streaming even though the preceding resident run fit, and that selection
still requires workload proof and correction if reproduced.

The follow-up performance batch keeps resident LTX alternatives eligible when
their only uncovered deficit is storage already released behind completion
fences; the physical claim then performs its bounded settle and exact retry.
Streamed LTX depths now have distinct cost identities, so a measured streamed
forward cannot overwrite the resident compute model. Pageable H3 text weights
now fill multiple existing boot-owned pinned-ring buffers concurrently before
ordered DMA submission. The ring's pinned byte charge is unchanged, and the
copy width and logical chunk size are INI settings. The acceptance harness now
requires balanced reservation telemetry, captures status/readiness frames, and
measures simultaneous SDXL stage intervals rather than inferring execution
concurrency from reservations alone. The full source build completed; workload
performance evidence remains pending.

Production scope correction: the owner uses the tagger and does not use
captioning/VLM inference. Further captioning/VLM redesign and validation are
out of scope. Completed source edits remain an unvalidated checkpoint; effort
is redirected to tagging, generation and shared memory/execution infrastructure.

The current source tranche moves tagger model/image preparation to a CPU stage,
removes its private GPU pool and whole-card forward serialization, and declares
native operator storage through normal stage admission. It remains unbuilt.
Z-Image and Flux2 now share prepared prompt token IDs between planning and GPU
execution; Qwen3 diffusion text encoding owns its rotary tables per invocation
and no longer probes driver memory after groups of layers. The new text tensor
liveness replay is not yet a complete image-family stage declaration.

Private/streamed copies now register exact representation and lane-specific
tenants; previous copies could replace another lane's residency row. Physical
admission and cost selection use the chosen lane's compatible copies, and a
failed lane claim still allows a sibling with different resident storage.
Native attention records individually padded helper allocations and supports
empty conditioning without inserting a synthetic token. Callback block loads
now require declared ring layouts; conversion scratch uses workspace ownership.
Direct generation/batching APIs are being removed as obsolete alongside the
stage implementations. SDXL and Anima now prepare advanced prompt schedules
before denoising instead of reloading/re-encoding inside the denoise stage.
These are source milestones only. Full family declarations, resident/streamed
mode integration, host oversize progress and release validation remain open.

September 14 continuation: diffusion text encoders now share one strict prepared
source loader, with distinct resident and streamed-depth component identities.
Text plans cover base weights, ring layouts, source conversion, prompt tensors,
rotary tables, attention alternatives and packed Anima conditioning. Operator
metadata is replayed once per tile geometry and reused across residency choices.
Anima text adapters are moving to pooled CPU-prepared factors; their storage and
forward integration remain in progress. The SDXL combined hires/decode and hidden
forward-retry paths have been removed. LTX VAE source now uses explicit convolution
storage, halo-aware decode tiles and a fused PixelNorm/SiLU output allocation.
Remaining declarations include image-family denoisers/VAEs, SDXL UNet/samplers,
LTX transformer/text operators and H3 operators. NVENC internal allocations and
host over-capacity progression remain unresolved. This checkpoint has not been
built or executed; the stopped service still has no new passing workload result.

## Current coordinated implementation batch

The latest owner directive authorizes parallel implementation and continued work
through local production readiness. CHECKLIST.txt remains the release gate;
checkpoint commits do not end implementation. Host, stage-plan and execution
lifetime details are maintained in HOST_MEMORY_PROGRESS.md,
STAGE_PLAN_PROGRESS.md and EXECUTION_LIFETIME_PROGRESS.md respectively.

The allocator now accepts separate durable, workspace and external commitments.
It charges actual covered VMM granules per lifetime population, counts shared
edge granules once, and rechecks the selected allocation's fragmentation under
the same lock before mapping. Remaining commitments share usable slack in their
own population instead of charging that slack twice. Fenced and quarantined
storage retain their coverage. Read-only execution projection uses the same
claim preparation and physical ledger as admission. Scalar runtime budget growth
is replaced by validation against the selected plan; incomplete declarations
cannot enter GPU execution. The stage plan is committed before inbox publication.

Device lifetime admission is now separately available from capture-sensitive
admission. Reentrant device claims share one per-thread driver-gate hold without
recursively locking shared_mutex. New holds are nonblocking; abandonment drains
existing users after closing new admission. Graph and encoder operations can use
this protection without preventing their own capture admission.

These source changes remain UNBUILT and UNTESTED. Stage plan migration, library
workspace planning, host oversize resolution and full engine mode consumption
are still in progress. No checklist release gate is marked proven by this batch.

Further source integration now captures the actual bus input tensor owners once
for placement and physical admission. The card claim retains these owners through
completion. Same-device storage is counted once by its actual storage identity;
cross-device destinations use actual tensor bytes. Failed physical admission
re-scores the remaining execution alternatives against current residency, trying
each at most once. Provisional stage metadata closes duplicate-dispatch and
configured-parallelism races. Dispatch rollback clears its committed plan.
Stage/engine/model preference policy is installed at startup alongside bans.

Generic generation host preparation is now attached to individual stage
dependencies rather than pinning every family source for the entire job. The
obsolete per-block raw-file fallback is removed. Convolution and attention
backend/workspace preparation, tagger preparation, LoRA temporary peaks and
complete leaf resource declarations remain active implementation work. The
checklist now separates completed source milestones from the still-open build,
workload and release gates. Local execution remains stopped and unvalidated.

Operator preparation details are now in OPERATOR_MEMORY_PROGRESS.md. Native
convolution and NVFP4 execution consume prepared algorithms; generic attention
calls consume declared native backend geometry. Caption source/image/token
preparation is split into a CPU stage with a prepared-pixel bus output. The
LoRA metadata allocator initializer is wired before worker startup. Exact full
family and auxiliary liveness declarations remain in progress; these changes
are another unbuilt source checkpoint, not permission to resume production.

## Stage-dispatch replacement in progress

The current source removes whole-DAG home-card acceptance, whole-job exclusive
holds, the co-residency refusal loop, separate tail dispatch, and the scheduler's
duplicate committed-family byte gate. All ready GPU stages now enter one pool;
CPU preparation remains separately bounded. A physical-card stage claim is
installed before inbox publication and retained through runner completion.
ReadyPool now checks the enqueue epoch before accepting a claim.

This checkpoint is deliberately UNBUILT and UNTESTED. It is not the completed
redesign and must not be started. The runner now accepts stages only; tagging
uses the common job/DAG/result path; opaque generate and whole-job fusion
execution are removed. The unused broker accept map, DAG accept gate, tail
queue, and progress-bond header are deleted. Card video-state exclusion and its
advertisement are replaced by actual active-stage accounting. Runtime reserve
sites borrow/extend the dispatch claim and no longer create shadow grants or
wait in a second admission queue. Family footprint guesses and their admission
inflation/hold-down machinery are removed from advertisements. The remaining
completed-geometry profile reader is named pixel_profiles and owns its refresh
tasks through shutdown. No tests or build cycles have run.

Further implementation: model allow/deny lists now bind placement and the
runner enqueue boundary, instead of filtering advertisements alone. Engine bans
use explicit configuration; a card missing one operation from a whole-job
capability can still execute a permitted stage. WorkQueue assigns the exact
stage attempt and queues assignment events while the inbox is locked, before
execution becomes observable. The provisional home-pin flags are removed;
recovery locates peers through actual physical-card stage claims. Claim insert
and resize compute the prospective budget before mutation, and failed inbox
publication rolls back the claim. Uncertain CUDA completion retains the claim
on the offline device. These are source changes, not validation results.

The next source batch replaces SDXL stage weight constants with immutable
CPU-prepared tensor storage metadata, uses effective VAE precision in both
sizing paths, and resolves override identity/header before GPU dispatch.
Promoted UNet storage is read from the actual pooled representation when
available; first-promotion peaks and workspace declarations remain unfinished.
Missing embedded VAE data now surfaces explicitly instead of using a guessed
size (the checkpoint pool's component-selection identity still needs repair).
Placement no longer subtracts every resident component bearing a checkpoint
label from an unrelated stage's cost. Runtime SDXL lifetime pins now precede
make_room. Stage-success publication moves after resource-guard destruction,
stream completion, claim release and lane readiness. This batch is UNBUILT and
UNTESTED; no runtime success is claimed.

Host checkpoint keys now include prepared dtype and embedded-VAE selection;
the CPU warmer uses the same key function as job preparation. The replaced
untyped checkpoint wrappers and direct generation/batch entry points are
removed. GPU SDXL preparation only binds completed CPU state and cannot read
or bake a missing checkpoint. Component-selection variants use distinct checkpoint keys; component sharing
is implemented in the later source batch below.
Dispatch sharing credit now retains pins on the exact resident tokens through
completion; claim destruction releases those pins outside the admission lock.
Planning exceptions are contained to their attempt so cancellation of prepared
metadata cannot kill the scheduler thread. These changes remain UNBUILT and
UNTESTED. Local service remains inactive, Restart=no, NRestarts=0.

The physical ledger now has explicit external-allocation claims. The debit is
published before freeing idle backing for a driver allocation; VMM commits,
available-byte reporting and admission ceilings include it. NVENC input
surfaces use linear driver allocations with a four-byte-aligned row width and
one ledger charge per surface, retained through the existing completion-owned
frame ring. The layout helper supplies the same rounded surface bytes to LTX
and H3 stage estimates. This follows the CUDA-device-pointer pitch contract in
third_party/nvEncodeAPI.h (NV_ENC_REGISTER_RESOURCE) and the
[NVIDIA encoder guide](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/pdf/NVENC_VideoEncoder_API_ProgGuide.pdf).
Codec-owned session/DPB/bitstream allocations still need their own explicit
plan; the existing internal-session estimate is NOT proof of capacity.

Every VMM physical-handle release now checks the driver result. Failed
releases retain the handle and its byte charge in preallocated quarantine
metadata; they never return to the reusable pool. The /vram endpoint exposes
external owners/bytes and failed-release bytes. Generic allocation no longer
waits up to four seconds for other lanes' pending frees. Streamed-ring overflow
now rejects a malformed storage declaration instead of falling through and
assembling a block with incompatible lifetimes. Completion failure explicitly
fails the owning stage while keeping its resources charged.

This entire batch is UNBUILT and UNTESTED. Full library workspace ownership
and exact resource alternatives remain incomplete. External stage-envelope
consumption is implemented in the later source batch below. No real workload has run on this
source and the failed 60/278 baseline remains the acceptance evidence.

The watchdog now collects driver memory telemetry without trimming, changing
capacity, or ratcheting a reserve. The mutable budget-squeeze counter and its
public controls are removed. Physical idle release takes an explicit requested
byte count and excludes active/fenced/quarantined owners; it no longer accepts
driver-free thresholds or an independent retention floor. Encoder startup and
runner recovery no longer guess a 512 MiB driver-free target. NVENC failures
preserve their actual status rather than reclassifying unsupported-device
errors as memory shortages. Upscaling and block-prefetch budgeting require the
managed ledger, with no runtime driver-free fallback. The obsolete driver-yield
entry points are removed. This checkpoint remains UNBUILT and UNTESTED;
codec-owned allocations and library workspace planning remain incomplete.

Encoder teardown now checks unmapping, bitstream release, unregistering,
surface free and session destruction in ownership order. Failed release keeps
the remaining resources and charges in quarantine. Resource owners are installed
before driver initialization, so partial initialization uses the same cleanup
path rather than invoking unchecked destructors. Move-assignment and destruction
retain the whole encoder implementation if graph capture prevents cleanup.
The physical space owns a preallocated deferred-release queue; ordinary frees
process only their own object. The reaper dispatches queued cleanup through
owned tasks per device, outside allocator locks and GPU execution lanes, and
joins those tasks before shutdown. Cleanup holds the device driver gate so
abandonment cannot race it. All changes remain UNBUILT and UNTESTED. Local
service was observed inactive/dead, Restart=no, NRestarts=0 after this batch.

SDXL preparation now uses shared component producers keyed by source contents,
component domain and precision, with payload aliases for cross-checkpoint reuse.
The index holds weak references; pool entries remain the owners and continue
charging the actual shared Weights identities. Completed components and existing
producers are selected before reading tensor storage. Each producer publishes
all its own components before waiting for another loader, and failed producers
wake their waiters. The safetensors reader accepts a selected set of prefixes,
coalesces their file ranges into compact owned storage, and keeps the full
validated header for metadata; materializing an unselected tensor is rejected.
A request adding an embedded VAE reuses its prepared UNet and text encoders.
Previously unknown identical components canonicalize after their first hash.

Host conversion now writes directly into each final master slab, removing the
intermediate memoized clone from SDXL loading and retaining integer buffers in
their original dtype. Payload persistence and checkpoint representation keys
have new namespaces for that storage contract. Read telemetry counts selected
tensor bytes; pure component hits do not produce a full-file read sample.
Loader workers join safely if thread creation fails. This batch remains
UNBUILT and UNTESTED. Whole-checkpoint host reservation estimates still need
to be replaced with selected preparation peak claims; other model families
still need this preparation path. CPU LoRA baking still constructs whole
component variants and needs finer sharing of unchanged allocations.

External surface charges now name their immutable stage identity. The physical
ledger enforces each stage's external-byte limit while publishing the charge;
parallel callbacks cannot exceed that limit through separate prechecks.
Admission reads the physical ceiling and external owners in one snapshot and
counts those bytes inside the active stage's private envelope. If its stage
has completed, the same surviving charge counts independently until cleanup
proves release. This removes the former double subtraction of active external
storage without refunding deferred or failed releases. The /vram records expose
the stage identity. This integration is UNBUILT and UNTESTED. Generic VMM spans,
persistent intermediates, graphs and library workspaces still need consumption
and lifetime integration with execution commitments; this external slice does
not establish full stage fit.

Transient and library-workspace allocations now retain a shared immutable
execution identity from the GPU runner. The existing allocation-lifetime map,
including frees still waiting for stream completion, supplies admission with
actual storage grouped by owner. Active execution storage consumes its private
commitment; outputs and workspaces surviving producer completion remain charged
independently. Unowned boot workspace is also included. /vram exposes these
owner/byte groups. Faulted arenas cannot provide a new execution ceiling.
This batch remains UNBUILT and UNTESTED. Allocation-time enforcement still
needs to transact with commitments before serving spans; graph pools, resident
slots, streamed rings, cross-thread preparation and input-sharing credit need
the same integration. Grouping existing live spans closes one accounting gap
but does not establish an atomic reservation-to-allocation contract.

Host-pool publication now owns the preparation reservation until model insertion
atomically replaces it. Publication counts only new allocation identities and
recomputes those identities after an eviction unlock. Failed production retains
the per-key latch until storage cleanup and error publication finish. LRU touch
uses allocation-free splicing; insertion rolls back its list node on map failure.
Observer exceptions cannot contradict a success already delivered to waiters.

Normal and emergency host eviction now share checked retirement. A candidate
remains in the map while GPU unloads run outside the pool mutex. Retirement
rechecks ownership and device copies after relocking; a new holder or declined
release preserves the entry. Removed storage remains charged through destruction
outside the mutex, and eviction callbacks run after that cleanup. Dead-master
reaping also destroys detached owners outside the pool lock. This batch is
UNBUILT and UNTESTED. It fixes ownership transitions, not host preparation sizing:
whole-file estimates, selected-component peak claims, cross-pool shared allocation
ownership and host capacity resolution remain unfinished. The local service is
inactive/dead with Restart=no and NRestarts=0; no workload or build ran.

SDXL preparation now selects shared component producers inside the checkpoint
winner, protects already resident owners of reused allocations, and declares the
compact source plus aligned destination layout before payload allocation. The
safetensors reader provides its validated header and selected storage bytes to
that declaration. Disk permits start after host eviction and end before CPU
conversion. The replaced gated-producer API and whole-file clean-load estimate
are removed; CPU baking uses the planned-producer API without a disk permit.

HostWeightSlab replaces partial pinned slabs plus per-tensor pageable fallback.
Each declared allocation is wholly pinned or wholly pageable with the same
capacity. Tensor placement cannot allocate outside its declared layout. Pool
allocation visitation now counts actual slab capacities and distinct external
tensor storages, including padding and storage shared across Weights objects.
Prepared SDXL component slabs split their own allocation leases from the peak
claim before allocation. Binding transfers pending bytes into physical-owner
rows atomically. Rows survive checkpoint failure, publication, eviction and
shared tensor lifetimes until the storage owner releases them. A failed pinned
free retains its preallocated owner, physical census and allocation lease in
quarantine. Eviction does not add a second temporary charge for bound storage.

This batch remains UNBUILT and UNTESTED. Source-buffer release still uses the
older safetensors ownership path; capture-sensitive host allocation/release is
not yet coordinated with device capture. Cross-pool allocation attribution and
unconverted host allocations still need the same lifetime ownership. CPU bake
workspace/peak sizing remains incomplete. Existing host admission can still
proceed without resolving insufficient capacity; these layout/ownership changes
do not prove that every accepted job fits. No build or workload ran.

Managed host allocation records now carry their funding ledger through every
pool visitor. A baked checkpoint in another pool can reuse a prepared allocation
without charging it again or claiming its bytes as locally reclaimable. LoRA
master visitation also uses actual storage identities. The allocation ledger and
mutex are shared lifetime state, so surviving views and failed-release quarantine
cannot access a destroyed ModelPool during shutdown.

Safetensors source storage now uses the same owned slab allocator and checked
release path. The selected-read declaration splits a source allocation lease
before reading; views retain that storage directly rather than the parsed file.
SDXL releases the source after conversion, before component publication or peer
waits. The unused pin_host registration API, unchecked source-buffer frees,
MemAvailable/fixed-margin eviction loop and unbounded allocation retry are
removed. Generic full-file readers also use the storage owner, but their callers
still need explicit pre-funded plans. Allocation failure is not a fit strategy;
host capacity resolution and those remaining caller plans remain required.

This continuation remains UNBUILT and UNTESTED. Capture-safe host allocation and
release, allocation ownership for dynamically transformed/unconverted masters,
complete CPU bake peaks, and the GPU commitment-to-span transaction remain
unfinished. Pinned free failures retain their storage and charges; capture
coordination must prevent avoidable failures before real acceptance resumes.

Host pinning, pinned-cache reclaim and slab release now enter the process-wide
capture-sensitive gate. A preparation denied pinning by capture takes pageable
storage with the same layout and does not report a pin failure or perform a CUDA
call. Pinned releases denied by capture transfer their preallocated node and
allocation lease into deferred ownership. One owned reaper task processes one
host owner per pass, without blocking allocation or the event reaper on unrelated
frees. Shutdown joins cleanup tasks before its final host retirement sweep.
Failed releases still quarantine; deferred releases remain charged until cleanup.

This source batch is UNBUILT and UNTESTED. The capture gate's existing two-second
drain deadline remains a separate defect: long pin/free or other driver batches
can exceed it. Replace deadline-based failure with coordinated capture admission
and an appropriate eager execution alternative. Also migrate the remaining
unfunded full-file readers and transformed host masters, finish actual host
capacity resolution and bake peaks, and complete GPU allocation consumption.
The local service was observed inactive/dead, Restart=no, NRestarts=0 after the
preceding source batch; no service restart, build or workload occurred.

Capture admission now checks and acquires the process gate without waiting.
The two-second deadline, condition variable and throwing gate-entry path are
removed. Allocator capture marks require the session's prior admission and only
balance nested ownership. Stream/session creation reports current contention
before creating CUDA resources. LTX keeps its eager result and retains the same
warmed session and static I/O when capture is temporarily unavailable; later
steps retry admission without repeating the three warmup forwards. Pending
sessions use the same geometry, dtype and device checks as completed graphs.
Conditioning and position buffers live on the capture device and are refreshed
before capture/replay. Both video and audio graph outputs are checked against
the eager reference. Actual capture and verification failures now surface on
their attempt instead of permanently disabling graphs and reporting success.

Graph retirement owns the whole session when another capture prevents cleanup.
Warmed pools are tracked even before capture_begin, fixing the abandoned-warmup
reference leak. Cleanup switches to the owning device/stream, checks graph and
executable handle destruction, and quarantines the session and retained pool
ownership on uncertain release. Such failure marks the arena/device unusable.
Routing and nested capture marks can be balanced without releasing pool storage;
pool-reference cleanup stops if it cannot demonstrate progress. The periodic
reaper dispatches graph retirement on an owned task, and shutdown joins it before
the final retirement sweep. The replaced unconditional graph cleanup path is gone.

This source batch is UNBUILT and UNTESTED. Capture contention no longer waits or
permanently disables the optimization, but complete graph workspace/storage
plans and allocation consumption remain unfinished. Pending graph preparation
currently retains its storage while eager execution continues; it must consume
the same authoritative stage/physical capacity as all other live work. Generic
host loaders and transformed masters still need complete funded preparation,
and unresolved host capacity must be arranged before allocating. None of these
source changes establishes acceptance or fixes the failed-workload baseline.

Execution funding now lives in VmmSpace under the same mutex as span reservation
and external allocation publication. Gpu retains scheduling metadata and resident
pins, but its separate byte-envelope calculator and encoder-only limit are removed.
Resident publication binds exact resident names to funded allocation identities;
credit survives only for those actual spans. Every ordinary allocation, whole
weight slot, streaming ring and private graph block is debited before mapping.
Cached graph blocks and pending stream frees keep their debit. Fenced slot
retirement refunds only after its covering events settle; quarantined backing
retains funding. Slot refill transfers the existing charge before writes begin.
Encoder surfaces consume the same remaining commitment as tensors and workspace.
Admission can make one cost-ranked eviction pass outside the accounting and
scheduling locks, then rebuild sharing and revalidate. A plan overrun is a planning
error, not an OOM that should destroy or retry the card. The status endpoint now
reports storage, external allocations, commitments and remaining bytes from one
execution-ledger snapshot.

Resident sharing now captures allocator references at residency publication and
requires that same pinned token and payload when admission reads them. The
allocator revalidates each allocation ID under its mutex and counts duplicate
references once. Final tensor release and whole-slot tenant release end future
sharing eligibility while retaining the physical charge through pending CUDA
uses. Slot refill mints a new contents generation even when its address and
physical backing are reused. This replaces admission-time scans by tenant name,
which could otherwise credit retirement tails from an older same-name copy.

The owner explicitly resumed implementation without testing after the proposed
build checkpoint. NO BUILD OR TEST WAS STARTED. This batch remains UNBUILT and
UNTESTED; the local service remains inactive/dead, Restart=no, NRestarts=0.
The ledger change is not a claim that all declared plans fit. Physical granule
fragmentation still needs integration with exact execution-plan sizing, retained
intermediate/graph/ring inputs need explicit sharing declarations, and all helper
allocation threads need their execution scope audited. The directly inspected
weight/staging, LTX/H3 forward and encoder paths issue their CUDA allocations
on the calling stage thread; the LoRA run_pool sites are CPU bake workers.
This does not establish that every loader/library helper propagates ownership. Admission's bounded
eviction can still decline behind live fences; the scheduler's progress and
resource-plan alternatives remain unfinished. Complete those mechanisms before
resuming builds and real workload validation.

Still required: exact per-stage component/workspace declarations, resource-plan
choice for streaming/tiling, complete sharing/plans for persistent intermediates and external
library allocations, physical-granule integration of stage commitments, and a
full review of cancellation/publication ordering across dispatch and completion.
The current claim envelope is not proof of actual memory fit. Existing stage
cost declarations still include guessed constants; runtime extension can reject
an underestimated envelope and must be replaced by complete pre-execution plans.
The CUDA unknown-error diagnosis is not resolved by these untested changes.

## Immediate continuation

The normal main checkout is the only workspace. Recent source checkpoints:
24acbcf removes driver-snapshot memory policy; dabc37b checks and defers encoder
teardown; 079d855 shares SDXL component preparation and selected source reads;
88e9c20 consumes external allocations inside stage commitments; 4500ea6 retains
execution identities on transient and workspace allocations. All are pushed,
UNBUILT and UNTESTED. Do not start the old local binary against this source or
resume the workload until the replacement mechanisms are substantially complete.

The allocator now commits execution envelopes and span funding in VmmSpace as
described above. Continue with exact physical-granule plan accounting, shared
intermediate/graph/ring inputs, helper-thread execution ownership, and bounded
progress when an eviction's fences have not retired. Review every slot reuse,
rename, private-pool reuse and cancellation transition against the central ledger.
Do not refund on tensor-handle destruction or treat source changes as acceptance.

The host-loading follow-up must place shared-component selection inside the
checkpoint pool's winning producer but before reserve_host can evict useful
masters. Creating component producers before the checkpoint single-flight
selection can deadlock: a checkpoint winner could wait for a component whose
producer is itself waiting on that checkpoint. The whole-file clean-load estimate is now replaced by selected source and
aligned component layouts. The winning producer transfers its remaining
reservation into insertion, while each component slab owns an independent
physical allocation lease. Failure cleanup retains surviving components' leases.
CPU baking and the other model families still require complete peak plans.

Host publication/retirement checkpoint: 88434b3. The following source batch
replaces whole-file clean-load reservation and partial slab fallback as described
above. Immediate follow-up: complete graph workspace/storage plans and allocation
consumption, fund generic readers and transformed host masters, and resolve
actual capacity before allocation. Capture deadline failure is replaced by
nonblocking admission and eager progress with retained preparation. Host pinning and release
now use capture-sensitive admission and retained deferred ownership. Source-buffer leases and managed
cross-pool attribution are implemented in the subsequent source batch above. Storage leases now make component
failure ownership explicit; do not replace them with checkpoint-scoped refunds.

Dispatcher::prepare_pipeline_for_generate still resolves registry entries,
waits for hashes, resolves LoRAs and chooses bundles on GPU lanes for non-SDXL
families. Inspect actual component master creation before moving these paths:
Model::ensure_master currently receives a loader from materialise(), so simply
warming a raw file would not complete the required host representation. No
runtime memory-fit claim can be made until these declarations and ownership
transfers are complete.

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
not retried successes.

## Validation checkpoint

Both daemon and standalone test build passed, including the stage-body bus
access check. The VMM suite passed on native CUDA devices 0 and 1, including
pinned-host copy integrity, 200,000-operation driver-call-free reuse per device,
fence/retirement exclusion, mapped-interior/larger-block reuse, and 800 concurrent
GPU buffer integrity checks per device while explicit reclamation ran. Logs:
`logs/build-vram-transaction-final.log`, `logs/vmm-transaction-check.log`.
This does not establish scheduler or complete workload correctness.

The local service was stopped for exclusive GPU tests. Its SIGTERM handler
prints a FATAL/backtrace block even for an ordinary systemctl stop; this was
not an allocator fault. The local service had live network work before stopping.
For workload testing, the ignored local `conf/foxburrow.ini` listener was changed
from `0.0.0.0` to `127.0.0.1`. Keep that isolation while the rewrite is under test.
No remote configuration or process was changed.

Additional source violations found during review: main.cpp still accepts
environment overrides for logging, upstream allocator configuration, and GPU
visibility, and constructs CUDA_VISIBLE_DEVICES itself. Remove those paths
and expose any needed settings through INI/API. Existing watchdog capacity
actions still use driver-free measurements. These remain outstanding.

## Next work

Finish reading memory ownership and recovery end to end. Capture bounded
historical log windows for the cited failures. Inspect production-shaped test
tool behavior. Design one coherent allocation/placement/reclamation model
against the owner requirements, implement a substantial replacement batch,
then build and validate locally. Keep this document current with actual
progress and evidence; source inspection is not runtime validation.

## Mixed workload failure and admission rewrite

The isolated local run `91f8f974600d4b51993774b36206cc79` completed all 278
jobs: 78 succeeded and 200 failed. Evidence is under `logs/testset/<run-id>/`.
Of the failures, 197 followed acceptance: 56 cuBLAS internal errors, eight
cuDNN internal errors, 38 CUDA unknown errors, 82 placement/co-residency
refusals, and 13 cold-infeasible failures. Three claims were refused before
acceptance. The log window was valid; the original narrow tripwire set found
zero matches, which must not be confused with a successful run.

A second source batch replaces availability with physical headroom plus
unfenced reusable backing. Virtual-address vacancies no longer add a second
credit for the same idle physical pages. Eviction planning can count backing
already released behind completion fences to stop selecting excess victims,
while admission still excludes that backing until completion.

Configuration now requires an INI; command-line settings other than its path
are removed. Logging uses `[server] log_level`. Runtime-policy environment
overrides are rejected before library initialization. GPU discovery retains
native CUDA ordinals and gives only enabled UUIDs their configured execution
lanes. Disabled identities receive no arena, staging ring, or boot re-anchor.
This batch is not yet built or tested. The running daemon is still the first
allocation-transaction build, isolated to loopback.

Continue with library handle/workspace ownership and the remaining outer
arena/scheduler/watchdog control loops. Boot prewarming on the main thread
alone cannot establish every lane's library state. The runner also has a
serialized per-thread BLAS warmup; inspect it before replacing that contract.

## Library startup ownership

Verified installed libtorch `2.13.0+cu132`, build hash
`cf30153c4c131c8164ee7798e5022d810682e2cb`, against its exact upstream
`aten/src/ATen/cuda/CublasHandlePool.cpp` and `aten/src/ATen/cudnn/Handle.cpp`.
Workspace maps are mutex-protected, handles belong to execution threads,
and CUDA BLAS/Lt share their workspace by default in this build. Removed
obsolete claims about unprotected map insertion and a universal pair of
persistent workspaces per lane from the runner initialization.

Runner initialization now creates BLAS, Lt workspace and cuDNN state on each
execution thread before a scheduler startup barrier. Warm tensor production
and consumption share a stream. Startup errors abort startup rather than
quietly deferring resource failure to the first accepted job. After all runners
and pinned models initialize, a final boot-only measurement seals each arena's
physical ceiling; probes start afterward. No runtime measurement is introduced
by this path. Added sealed-budget/admission coverage to vmm_check.

Library internal failures now retain service-fault classification rather than
blaming request parameters. The workload log tripwires include BLAS/DNN internal
and allocation errors and CUDA unknown errors. These changes await the next
combined build and local workload run. The existing runtime watchdog and
unmanaged late library/module allocations remain unresolved.

## Second validation and ownership handoff replacement

Build `56a3ddf` passed; the final incremental build had no work. The complete
VMM suite passed on both GPUs, including boot-capacity sealing. The local
service started at 05:10:26 CDT with native cuda:0 = 5090 (three lanes),
cuda:1 = 5080 (one lane). Final measured external boot ownership was 1019 MiB
and 511 MiB respectively; arena ceilings were 31090 MiB and 15330 MiB.

Run `11bcd9432ea84c3bbb1029f47b4ba4c1` failed: 26 successes, 56 errors,
196 uncompleted fixtures. It was interrupted after more than five minutes
without another result. Saved partial evidence includes 19 library/device
tripwire lines. No claim of complete workload coverage applies to this run.
The local service was stopped afterward. Loopback isolation remains in the INI.
Startup sealing did not eliminate late cuBLAS errors or MemCreate refusals.

The next source batch replaces manual handoff protection with a lease carried
by every returned DeviceCopy, including warm probes. A counter acquired under
the publication lock releases only when the final external copy disappears.
The drop path rechecks both handoffs and adopted outer/inner module holders
under that same lock. Former unload callbacks checked holders before taking
the drop lock, permitting an adoption between the check and erase. All model
unload callbacks now delegate to the common atomic check. The unused borrowed
reference API and manual copy_on_held/release_handout path are removed.

The harness now has a whole-run INI deadline and handles stop signals by
cancelling its active claims and recording interrupted versus unsubmitted
fixtures. These source changes are not yet built or tested. The five-second
retention veto remains pending the ownership validation and remaining provider
review. Do not describe the scheduler, watchdog, or late library allocation
problem as solved.

NVIDIA's CUPTI documentation forbids allocation/driver API calls inside its
callbacks (except specified synchronization calls). Therefore a CUPTI callback
that reclaims VMM backing is not a supported solution. No such callback or
runtime driver-free policy was added in this batch.

A separate transfer defect is now corrected in source: the shim delegated
cross-device copies to the stock allocator, whose expandable-segment census
does not include our VMM backing. It consequently chose cudaMemcpyAsync on
non-peer-access cards. The installed allocator header and exact upstream
CUDACachingAllocator.cpp explicitly require cudaMemcpyPeerAsync in that case.
Local NVML topology confirms peer reads are unsupported between the two cards.
The shim now selects the explicit peer copy for every cross-device transfer;
model_ownership_check also exercises managed cross-granule tensor copies in
both directions. This is an identified protocol mismatch, not yet established
as the cause of the mixed workload's BLAS errors. Peer-access mapping on cards
that do support it still needs review.


## Validated transfer batch and completion ownership

Commit 2433f00 built successfully. `model_ownership_check` passed on both local
GPUs, including 400 forced publication/adoption/retirement rendezvous rounds
and 20 cross-granule VMM tensor copies in each direction. The 256 MiB test
arenas deliberately fall below the daemon's legacy hires capability floor;
those startup diagnostics do not indicate a transfer-test failure. Evidence:
`logs/build-transfer-ownership.log`, `logs/model-ownership-transfer-check.log`.

The next batch captures the actual CUDA streams in TenancyPins and moves them
with the guard. Pin bookkeeping is one record per acquired pin instead of four
separately allocating parallel vectors. Failed synchronization retains the row
and slot pins plus the stage reservation until device abandonment; an explicit
completion-failure flag drives offline/quiesce recovery without inventing a byte
charge. The former catch-and-unpin path discarded the only completion guard.

The five-second eviction veto is removed. All idle owners enter the same cost
selection regardless of age; their publication/holder checks can decline
retirement atomically. The fallback walk tries each remaining owner at most
once and stops on actual reusable or fenced backing. The old reserve-stage
recovery ladder still exists; its protected-byte term now reports actual owner
refusals, not an arbitrary age window. Its waits and card-wide escalation need
further redesign. This batch has not yet been built or executed.

The second workload's failure-instant telemetry confirms driver-free memory
was only 1 MiB at the first BLAS error, with stock reserved/live both 32 MiB
and arena committed 30514 MiB. This supports external-library starvation as a
remaining cause; boot sealing alone does not account for later module/library
storage. No fixed extra safety margin is being presented as a solution.


## Completion batch validation

Build 97b1e66 passed all 106 build steps and the stage-body bus-access check.
`model_ownership_check` passed on both cards, including captured-stream pin
release from a foreign thread, retirement refusal while that stream is blocked,
and typed allocation refusal after completion failure. Protocol tests passed
result epoch validation, whole-run deadline cancellation, SIGTERM cancellation,
and exact accounting for interrupted versus unsubmitted fixtures. Evidence:
`logs/build-completion-ownership.log`, `logs/model-completion-check.log`,
`logs/testset-protocol-check.log`. Full workload output is currently
`logs/testset-completion-run.log`; its per-run evidence directory will record
the result. The daemon started locally at 05:48:20 with four lanes.

Further direct reading found another explicit asynchronous-lifetime violation
in video_encoder.cpp: a single NV12 surface is unmapped immediately after
NvEncEncodePicture and reused while up to three outputs are pending. The
bundled nvEncodeAPI.h requires unmapping after successful NvEncLockBitstream
for that input. A surface/registration/mapping ring tied to each pending
output is needed, including teardown and failure paths. No encoder change is
included in this batch. Existing encoder surfaces also allocate outside the
arena with cuMemAllocPitch; session-internal storage remains another external
consumer. These are separate from proof of the BLAS failure cause.


## Completion publication follow-up (unbuilt)

Further review found the stage body could mark itself Done and publish a final
job result before the runner's GPU completion check, which lived only in a
noexcept destructor. Stage bodies now prepare outputs and optionally retain a
final JobResult; WorkQueue commits success and promotes consumers only after
the executor's throwing stream barrier. The runner marks failed completion for
quarantine and keeps destructor cleanup from swallowing it into a success.
Removed the immediate stage-job-completion entry point and all body-owned Done
stamps. Failed attempts no longer feed the planner's completed-stage watermark.

Replaced source-extraction lifetime tests and inert queue fixtures with a
linked `job_lifetime_check` target using the actual Job, Stage, WorkQueue and
SchedulerDriver implementations. Covers deferred results, dependency promotion,
cancellation/failure before completion, old attempts, duplicate completion,
result revisions, terminal races and shutdown ownership. Test settings are in
`tests/job_lifetime.ini`; environment overrides are removed. This source batch
has not yet built or run. The ongoing mixed workload still executes 97b1e66;
its results must not be attributed to these later source changes.


## Third mixed workload result

Run `b838c6a16e8349829a4a364128f65273` on build 97b1e66 failed and was
stopped after sustained absence of further results. The harness completed its
own cancellation/report path: 32 successes, 60 execution errors, four interrupted
claims, 182 unsubmitted fixtures; all 278 fixtures accounted for. The log window
is valid and contains eight tripwire lines. Execution errors include 48
co-residency refusals, seven cold-infeasible refusals, two BLAS internal errors,
one illegal memory access, and two abandoned-context refusals. This is not a
successful mixed-workload validation and the new illegal-access report must be
investigated alongside the earlier library failures. The local service was
stopped afterward. No remote service was changed.

Source 9bd5a93 (completion publication) is being built separately and did not
run in that workload. Its validation log is `logs/build-completion-publication.log`.
The linked lifetime test replaces the old source-extraction fixture and therefore
must be built with the full core, not run using a stale extracted method body.

## Completion publication validation and encoder follow-up, 06:15 CDT

Build of foxburrowd, model_ownership_check and job_lifetime_check completed.
The real linked job_lifetime_check passed using tests/job_lifetime.ini, including
replacement identity, deferred success, cancellation/failure suppression,
duplicate completion, acknowledgement, terminal-state races, task destruction,
and scheduler warm-stop ownership. Test aggregate initializers were corrected
for the repository's warnings-as-errors build. This is not mixed-GPU validation.

The encoder used a single mapped input surface across pending output buffers,
unmapped at EncodePicture return, contrary to the bundled NVENC input-resource
contract. The replacement pairs each pending output with a separate surface,
registration and retained mapping; submission bookkeeping is fixed storage.
Output completion precedes unmap and reuse. Failed completion retains the
preallocated resource bundle, primary context and session permit for process
recovery and marks the device poisoned. No guessed memory reserve is added;
external encoder allocation accounting remains unresolved. This change is not
yet built or validated and is not established as the cause of the mixed-run
Gemma NVFP4 illegal access.

## Encoder validation, 06:19 CDT

The rewritten encoder and daemon build. Four concurrent sessions across native
GPUs 0 and 1 produced eight 512x320 clips containing 392 frames. The check uses
real VMM-backed inputs, alternate producer streams, immediate input release,
allocator reuse, NHWC/NCHW and uint8/float/bfloat16 chunks. Eight abandoned
sessions drained pending work; eight mixed-representation constant clips were
correctly rejected; all session permits were released. Independent decoding
verified exact frame count/order/geometry and the expected color regions.
Worst frame-average RGB absolute error was 1.741/255; worst region was 2.667/255.
Report: logs/video-encoder-check/decoded-report.json (local test artifact).

Validation first exposed two test conditions: 128x96 is below this driver's
encoder minimum, and the installed OpenH264 decoder drops SPS color metadata.
The final check verifies the actual SPS BT.709 limited-range fields before
explicitly supplying those values to decoded YUV-to-RGB conversion. Thresholds
were not relaxed. Testing also found and fixed mixed-scale clip statistics:
uint8 and float chunks now accumulate on the same normalized scale.

The dedicated check does not simulate a failed NVENC flush/unmap or establish
mixed-model workload correctness. Encoder allocations still occur outside the
physical ownership ledger. Stage transfers still force a host round trip in
StageBus and its cached-input migration; removing that path is the next batch.

## Stage transfer batch in progress, 06:23 CDT

StageBus and retry input-cache migration now share one completion-owned tensor
copy. Contiguous same-dtype GPU copies use the allocator's explicit peer-copy
primitive instead of an application-owned host bounce. A strided input is made
contiguous on its source card, avoiding peer-reading kernels against owner-only
VMM access permissions. The original source remains owned until both stream
waits succeed. A failed transfer leaves the original bus/cache tensor intact.

Input-cache migration no longer holds the cancellation mutex through CUDA
operations. A cache generation prevents an in-flight take from repopulating a
cache cleared during cancellation. Ownership validation now exercises actual
StageBus transfers with a delayed producer, last-source ownership, both card
directions, same-card alternate streams, strided inputs and cancellation during
transfer. This batch is building; no validation result yet.

## Xid correlation and concrete NVFP4 library defect, 06:30 CDT

Local kernel journal confirms Xid 31 / FAULT_PDE / VIRT_READ on PCI af:00,
5090 UUID GPU-c741bb0b-7a13-14bf-11ba-9086e1122a96:
05:13:41 PID 134634 address 0x7f718b648000 and 05:52:02 PID 154595 address
0x7f0433530000. Both runs load Gemma3-12B-NVFP4 immediately before scaled_gemm
fails. Both fault addresses are outside the recorded VMM reservations, which
start at 0x402000000 (native 0, 125264 MiB VA) and 0x2298000000 (native 1,
61632 MiB VA). No VA growth was logged in those windows.

The exact installed libtorch revision cf30153c4c131c8164ee7798e5022d810682e2cb
contains process-global first-device pointers in
aten/src/ATen/cuda/detail/BLASConstants.cu: get_user_alpha_ptr uses one cudaMalloc
allocation, and get_cublas_device_zero/one cache one cudaGetSymbolAddress result.
CUDABlas.cpp scaled_gemm uses those device pointers for tensor alpha. The alpha
storage is also shared across streams with no ownership/ordering. This is a
concrete multi-device/concurrent-stream defect, strongly consistent with both
fault windows and the high fault addresses; no recorded pointer yet establishes
an exact address match. The planned fix replaces the native NVFP4 GEMM boundary
with per-call owned device scalars and validates numerical results across cards
and concurrent streams. Do not describe it as proven fixed before those checks.

Both failed runs confirm the first-device sequence: run 11bcd943 loads Gemma
on native 1 at 05:11:09, verifies NVFP4 there at 05:11:12, then faults just
after loading Gemma on native 0 at 05:13:41. Run b838c6 similarly verifies on
native 1 at 05:49:39, then faults on the first native-0 Gemma at 05:52:02.
The direct cuBLASLt replacement and concurrent numerical test are committed
in 4bf5392; the batch is building. The old process-wide first-call verifier and
silent software-dequant fallback were removed with the replaced native path.

At 06:42 the linked pointer-ownership check confirmed the defect in the installed
binary without launching through a foreign address: requested cuda:1 returned
alpha 0x7fa31a600000 and beta 0x7fa31a800004, both owner cuda:1; requesting cuda:0
returned the same addresses, still owner cuda:1. The replacement executed on
both cards without an Xid, but its first numerical check exceeded the chosen
0.008 relative-RMS threshold in two cases. The reference had rounded decoded
operands to bf16 before multiplication. It is being replaced with independent
fp32 decoding; no numerical pass is claimed and no threshold was relaxed.

The stage-transfer check initially stalled because its first integer-add kernel
launch required CUDA lazy loading while the same stream was intentionally
blocked by an indefinite test host callback. GDB confirmed the main thread in
cuLaunchKernel from Tensor::add_, with the callback waiting on the test gate.
The standalone check was terminated with SIGTERM, not restarted automatically.
The revised check warms that kernel and bounds the callback wait through INI.
No new kernel Xid was logged during these checks.

## NVFP4 and transfer validation, 06:50 CDT

The native replacement passed all 128 queued GEMMs: four geometries including
1024x2048x3840, two simultaneous streams on each of the 5080 and 5090, eight
submissions per geometry, alternating bias/no bias and distinct activation and
weight global scales. Worst relative RMS versus independently fp32-decoded
quantized operands was 0.002162 (limit unchanged at 0.008). The initial test
normalization divided bias-inclusive error by the bias-free reference norm;
near cancellation exaggerated that ratio. Each result is now normalized by
its own full expected signal. No production numerical behavior was changed to
obtain this result. Log: logs/nvfp4-ownership-validation.log.

The revised delayed-producer StageBus test passed contiguous and strided copies
in both GPU directions and same-card alternate streams, cancellation during
copy, prevention of cache resurrection, peer copies and model ownership.
The real WorkQueue completion check passed again after the transfer changes.
No new kernel Xid was logged during these dedicated checks. These results do
not yet prove the full mixed workload or resolve late external allocation
pressure. The fourth unchanged canonical mixed run is next.

## Fourth mixed run and follow-up batch, 06:58 CDT

Run 51a0133744aa474087f9a584dcee58fe, PID 184297, started at 06:50:55 with
the native NVFP4, transfer and encoder replacements. Gemma loaded on cuda:1 at
06:51:07 and completed two LTX jobs; Gemma loaded on cuda:0 at 06:53:22 and
text encoding progressed to the connector. No new Xid appeared in that sequence.
The run has failed overall: repeated cuBLAS internal errors, FlashAttention
kernel-launch/unknown errors, and accepted-job admission refusals remain.
Some unknown errors occur with approximately 512 MiB driver-free, while later
failures occur with 1-31 MiB; do not attribute every failure to memory based
only on the generic exception text. The run is still finishing at this checkpoint.

The next batch removes obsolete LoRA corruption probes and the extra full-output
copy justified by a false NVFP4 workspace-alias claim. All linear paths return
owned output storage; low-rank fused and sliced updates already accumulate in
place. The concurrent numerical check now also mutates selected native outputs
while peer streams continue submitting. The LTX exclusive-module guard remains
pending an audit of all module mutation; its superseded scalar-fault diagnosis
was removed from the source comments.

CUDA driver error logging is registered through cuLogsRegisterCallback after
INI log-level configuration, before device work. It uses the existing logger,
makes no CUDA calls inside the callback and retains the sink for process
teardown. This collects the driver explanation for otherwise opaque errors
without environment settings. This follow-up batch is not built or tested yet.

Fourth run completed at 06:57:52: 60 successful, 218 failed, no missing or
interrupted fixtures. Failures: 144 co-residency refusals, 23 cold_infeasible,
51 CUDA unknown errors. The scoped log contains 9575 tripwire lines, including
repeated library fallback warnings; no new kernel Xid occurred. Ten upscales,
six background removals, three LTX videos and four H3 videos completed. This is
a failed workload, not recovery validation. Local service was stopped cleanly
at 06:59 for the following build and checks; automatic restart stays disabled.

At 07:05 the LoRA cleanup and CUDA error callback build succeeded. The expanded
NVFP4 check passed 128 numerical comparisons with selected outputs mutated in
place while independent streams continued GEMMs. An isolated library-pressure
check is being built from the failing 1536x10240x1280 half GEMM and bf16
attention geometry. It compares cold and primed kernels under the same
ledger-derived occupancy, with all test settings in INI. Driver snapshots are
telemetry; they do not set runtime occupancy. No pressure-check result yet.

Both initial pressure cases passed with 3 MiB driver-free after attention. The
cold and primed runs had identical physical footprints at execution. The first
check reserved both outputs simultaneously, leaving 15 MiB at the GEMM launch;
the revised check reuses the completed first output's storage so the GEMM also
runs at the requested pressure. This is investigation, not a passing production
claim. The pinned FlashAttention revision is
6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15: line 92 is the post-launch
C10_CUDA_KERNEL_LAUNCH_CHECK, not cudaFuncSetAttribute (lines 84-85). An earlier
failed library call may leave a thread error that surfaces there; current logs
do not establish whether that happened. No driver callback was active during
the fourth mixed run, so its underlying CUDA reason was not captured.

## Return to real daemon workloads, 07:12 CDT

Both isolated pressure variants passed with 3 MiB driver-free at the GEMM and
attention completion. Neither reproduced the mixed-run errors; do not infer a
memory-only diagnosis. The owner reiterated that real daemon workloads are
the acceptance criterion. Isolated checks are finished. The fifth unchanged
278-job mixed workload is starting with CUDA driver error logging enabled.
The local service retains Restart=no and the loopback-only listener.

## Owner-directed implementation phase, 07:15 CDT

The fifth real daemon run (67e557f3504044bfa449d60fc1ab4b42, PID 195441)
was interrupted after the owner reiterated HUGE SWEEPING CHANGES and roughly
98% implementation before testing. Harness SIGINT cancelled active claims and
saved its partial report; local systemd stop followed. This partial run is not
acceptance evidence. Do not run more isolated checks or another workload while
implementing the replacement scheduler and resource admission mechanisms.
Preserve progress with frequent commits and pushes on main, including incomplete
code, and keep the actual remaining scope explicit.

## Local restoration implementation, 2026-09-14 06:13 UTC

Owner narrowed immediate restoration to tagger, upscaler, background removal,
SDXL, Anima, H3 and LTX. Z-Image/Flux and unused captioning are deferred. The
shared stage/resource rewrite and family integrations are now being compiled
as one accumulated batch. The first build completed with integration errors;
fixes are in progress. No new daemon workload has run. The local service stays
stopped with automatic restart disabled; the last completed canonical workload
remains 60/278 passed and is failed acceptance evidence.

Shared Meta allocation tracing now follows actual sampler/model operators and
queries their native library workspace. SDXL, Anima, H3 and LTX integrations
are converging on that common mechanism. Immutable CPU-prepared text adapters
and baked DiT masters replace stage-local factor mutation and GPU bake guesses.
Anima DiT/VAE metadata replay and strict prepared loaders are newly landed and
unbuilt. SDXL block streaming, general intrinsic host oversize, and opaque
NVENC session storage remain explicit gaps. Final release status requires the
real multi-lane workload and tagger coverage, with no hidden successful retry.

## Accumulated build and local acceptance preparation, 2026-09-14

The third accumulated build is running in logs/redesign-build-3.log. Source
fixes from the first two attempts cover removed APIs, immutable host ownership,
family BF16 preparation, CUDA compilation, and the native metadata collectors.
No successful new binary or daemon workload has been claimed yet.

Native video sessions now have an implementation that retains maximum-geometry
resources initialized before the final boot budget seal, then reconfigures for
individual jobs. Boot accounting includes explicit encoder surface claims once.
This still requires driver-specific verification of EOS reuse, color/geometry,
and absence of late native allocation; the SDK offers no general no-growth
promise. General reclaimability of idle native encoder resources remains an
open efficiency requirement. It must not be hidden by a passing short clip.

The canonical 278-job fixture remains unchanged. A separate twelve-job JTP-3
fixture covers portrait/landscape geometry and concurrent protocol operation.
The driver now preserves actual result artifacts and checks tagger label/score
structure, model identity, finite confidence, sorting and threshold/top-k.
The local 5090 tagging ban was removed for this owner-requested validation;
the 5080's explicit tagging ban remains.

## Final compile integration checkpoint, 2026-09-14

The fourth full compile pass completed all family and native encoder sources.
Its only remaining errors were three signed lane-index comparisons in the
new tagger policy queries, now fixed. The fifth incremental build is running
in logs/redesign-build-5.log. Startup auxiliary warming now prepares host
masters rather than invoking GPU loading without a stage plan. Tagger cold
inventory is advertised independently of pinned GPU residency. Both local GPUs
are clear after the owner stopped unrelated processes; local automatic restart
remains disabled. No new successful build or workload is yet established.

## Successful build and real workload start, 2026-09-14 07:28 UTC

Build 6 successfully compiled and linked foxburrowd and passed the direct
StageBus-take source check. Revision c7284e3a includes corrected CPU device
labels for SDXL image publications. Local PID 378510 initialized three video
encoder sessions on CUDA 0 and one on CUDA 1, including EOS/reconfigure priming,
and opened the loopback API with four runners. Automatic restart remains off.
The unchanged 278-job protocol workload is now running; its result is pending.
Startup logged missing-current-context messages before cuBLAS primary-context
recovery; that initialization is under review. No workload pass is claimed.

## First replacement workload findings and corrective batch

Run 2c9b6420df534230ac31d2700f2a3270 was stopped on repeated structural
failures: seven failed, four interrupted,267 not submitted; zero tripwires.
Two SDXL text loads exceeded their claims because the allocator padded each
weight slot to2MiB while the executable tensor layout used512-byte alignment.
Weight slots now use that exact layout; VmmSpace continues to charge complete
physical granules and actual fragmentation. Streaming-ring alignment is unchanged.
The failed UNet loads exposed Meta-to-CUDA parameter binding rejected by ordinary
set_data; all active family loaders now preserve parameter identity through
shared inference-only binding. H3 lacked an exact index_select Meta implementation;
LTX NVFP4 heuristic descriptors lacked mandatory non-null scale-pointer metadata.
Both are corrected in source. Additional fixes establish runner CUDA context
before native handle initialization and match VAE projection input contiguity.
Build7 will compile the combined batch. The local daemon stopped after workload
cancellation with no GPU stages in flight; automatic restart remains disabled.
The failed run remains acceptance evidence and is not hidden by a later retry.

The corrective batch also replaces fatal polite-signal handling with an
async-safe notifier and ordinary-thread HTTP/work retirement. The existing
stop path previously re-raised SIGTERM and skipped graceful teardown. This
replacement still needs a real local stop under the workload. The protocol
driver now retains artifacts before validation, verifies generated image
geometry/nonuniformity, and decodes each returned video with ffprobe to verify
its geometry, frame count and frame rate within the configured job deadline.
These inspect actual daemon outputs and do not simulate inference.

## Shared workspace correction after build8 workload

Canonical run02d379a0bae74a81aca557302593f68b stopped with six errors, four
interrupted and268 not run. Text encoding worked on SDXL and LTX; SDXL
denoising exposed the shared asynchronous allocation mismatch. Logical Meta
frees reduced the plan while ordinary CUDA frees stayed charged behind events.
The replacement uses the existing private-pool same-stream best-fit reuse
mechanism for ephemeral execution workspace, in the workspace population.
Metadata traces now simulate the same cached-slot high-water, including native
scratch. Weight/ring lifetimes and explicit graph routing remain distinct.
Cached blocks retire individually after execution, so a published output does
not retain an entire stage cache. Outstanding physical charges survive fences.

Tagger run6fb2a91e88e74fd382709439e36c8506 rejected all12 claims before GPU
execution because the claim parser omitted tag. The new branch uses existing
TagJob stages and common attempt/result handling. No tagger pass is claimed.

The new signal coordinator drained application work on SIGTERM, but healthy
retained NVENC sessions held native library exit handlers in a hang. After
read-only thread inspection established that all application workers had
exited, the stuck process was terminated. The new source explicitly closes
healthy native sessions after final deferred retirement. Quarantined sessions
remain untouched; that shutdown path avoids unsafe native exit handlers after
application teardown. Automatic restart stays disabled.

Removed remaining Dispatcher family/checkpoint byte-estimate eviction paths.
The scheduler's committed stage plan alone chooses execution capacity. LTX
Gemma now retains only the requested token suffix in its layer history while
full-token attention remains unchanged, eliminating the large redundant history
stack. The combined replacement is not yet workload validated.

## Build 11 real workload and clean shutdown

The complete replacement compiled and linked, including the stage-bus tripwire.
Local PID411956 started four runners at03:27:38 on September14. Tagger run
d34f7b76a6434de7a0313209621f143c passed all12 JTP-3 jobs through the real claim
protocol, with concurrent lanes, warm reuse and validated finite label scores.
Canonical run ae16eda32c64496ea7fc8c6a1edb8850 recorded three SDXL failures,
four interrupted and271 not run; it was stopped after the shared failure
repeated on both cards. The convolution requested44,851,216 bytes against a
350,224,384-byte pooled workspace plan. This remains an execution-plan defect.

LTX text passed on CUDA0 in2,343ms including1,690ms load, with no plan overrun.
Its connectors passed after migration to CUDA1 in1,060ms including918ms load.
Streamed denoising then unwound cancellation; no finished video is claimed.
SIGTERM03:28:46 completed application shutdown03:28:47 and native retirement
by03:28:50. The process exited with status0. Both GPUs released their memory;
the kernel Xid/MMU snapshot was unchanged. Automatic restart remains disabled.

Use the byte-bounded daemon.log inside each run directory when investigating
failures: the append-only service log contains repeated time-of-day timestamps
from older runs. A historical baked-slot rename warning was initially mistaken
for this run; it is absent from the captured window and requires no new fix.
The next canonical run preserves all278 fixtures and original indexes, with
INI-selected early model representatives to reach each restored family before
processing the remaining fixture order.

The corrective batch replaces the attention replay's conservative buffer list
with the actual input-normalization and math execution sequence on Meta tensors.
Fused Flash replay preserves empty_like strides and native grouped-query views,
LSE and split-buffer allocation order; efficient replay returns the native
transposed output layout. Invented normalization buffers and a fabricated
contiguous output had changed subsequent aliasing and best-fit pool reuse.
H3 normalization now uses native layer normalization with explicit metadata
storage, and stage planning establishes its target CUDA context before replay.
These corrections await the next combined build and real workload.

## Build 12 broader family coverage

Build12 included commit3bd8680 and the native attention replay correction.
PID419726 ran four lanes at03:39:09. SDXL denoising passed the previous
workspace failure. Tagger run7df53737259d4b35aa602930a4adf2f2 passed all12 jobs
again. Canonical run e090e6bed96848d7beca3e4d2cc03ea3 reached every generation
family and stopped with15 errors, four interrupted and259 not run.

The errors exposed six distinct boundaries: RRDB lacked reflection_pad2d Meta
support; SDXL VAE omitted actual convolution geometry; H3's ring entries were
padded to2MiB despite a512-byte declared layout; BiRefNet's manual decoder
trace missed actual live tensors; clean Anima preparation failed to declare
its zero additional bytes over protected source storage; LTX text exceeded its
workspace in Gemma MLP on CUDA1. SDXL VAE and BiRefNet now replay their actual
networks, including native boundaries and shared tensor preprocessing. VAE
planning preserves actual latent strides and cross-card copy layout. The
other confirmed declarations are corrected, and H3 component handles now
release on exceptions and cancellation as well as success.

LTX remains unresolved: the264,241,152-byte pooled plan reached237,072,896
owned bytes before a31,457,280-byte MLP allocation failed. Native NVFP4,
ordinary tensor operators and pool eligibility reviews found no concrete
cause. New debug-level pool-growth, attention-layout and Gemma-layer records
will compare actual execution with Meta replay; local server.log_level=debug
controls them through the INI. Debug runs establish correctness diagnostics,
not production latency. The workload now has INI max_errors=6 to stop repeated
failures automatically while preserving every failed/interrupted/unsubmitted
result. Healthy shutdown again completed with exit0 and no automatic restart.
The next restoration run uses two video clients so both H3 and LTX receive
an early request while image clients exercise the other families. The daemon
still decides placement and concurrent stage capacity; this changes client
queue depth, not GPU admission.

## Build 14 outputs and scalar-allocation diagnosis

Build14 ran PID431740 from03:56:28. Canonical run
242538243fa8417cad121b8924d12c26 passed RRDB index9 with a validated PNG,
then stopped at its six-error limit: one pass, six errors, four interrupted,
267 not run. Tagger run fa31ff1762204796aba6dd8e107188c7 passed all12 jobs.
The background-removal request was interrupted before GPU placement.
Healthy shutdown completed with exit0 again.

SDXL VAE replay reached the tiled feather-mask path, exposing missing Meta
flip support. Anima's native_layer_norm fell into an unsupported composite
batch-normalization path; its explicit Meta hook now matches native CUDA
output, affine normalization and statistic storage. H3 passed ring allocation
but its streaming source dtype mapping omitted INT8, incorrectly treating
ConvRot weights as ordinary BF16; the existing INT8 branch is now selected.

LTX growth diagnostics narrowed the discrepancy to the pre-layer rotary
construction. Native pow.Scalar allocates output, then a wrapped device scalar
and redispatches pow.Tensor_Tensor; stock Meta allocated only output. The
installed cf30153c4c131c8164ee7798e5022d810682e2cb source and binary confirm
this. A shared Meta override now reproduces that sequence and dtype promotion,
preserving native arithmetic and exact cached-slot reuse. This covers Gemma,
H3 rotary construction and LTX DiT. The fixes still require combined workload
validation; no arbitrary workspace margin was added.

## Build 15 native operator boundaries

PID437413 ran canonical workload 8daf480ca3074225a8426015b65a87c6.
The four-client configuration reached background removal after the five-client
run repeatedly lost the four accepted-job slots. RRDB index9 produced a valid
PNG again. H3 text encoding passed in4.563s (3.747s compute,816ms loading).
The run stopped at one pass, six errors, three interrupted and268 not run,
with no tripwires. Full H3 output remains unproven.

Remaining failures are SDXL VAE convolution layout, background-removal relu
metadata, Anima abs.out metadata, and LTX Gemma workspace. The prior scalar
power override did not resolve LTX; growth records still diverge before its
first layer. Gemma rotary construction now reuses its fresh frequency vector
through the same ordered arithmetic, with an explicit wrapped scalar and
in-place elementwise operations. This removes the temporary expression chain
and makes native and metadata storage lifetimes identical at that boundary.
The change needs workload proof; it is not a claimed fix for the full path.

## Build 16 actual image outputs and shared resize defect

Commit2bbd99f built successfully. PID445178 booted04:18:59 with four runners.
Canonical run adbc9b6a292244db8287a81a0bfd3585 stopped at one pass and six
errors, mostly repeated LTX failures, before image-stage validation completed.
The driver now exposes INI max_errors_per_model=1 during diagnosis: subsequent
unsubmitted fixtures for a failed model remain explicitly not_run, tied to the
failed job IDs. Already accepted work keeps its real outcome. This does not
turn skipped or retried work into acceptance.

Unchanged build16 continued with run a116aa112c7346d0a2c9e0747be32b12. RRDB9,
background removal17 and SDXL0–5 returned validated image outputs. Final
counts were8 successful outputs,6 errors,263 not_run and1 interrupted. Two
CUDA-unknown tripwires prevent acceptance. LTX and H3 still failed; Anima
reached a BF16 input to a typed FP32 reduction. The latter is corrected with
an explicit conversion in the actual shared FBCache expression.

The LTX trace now has a concrete root cause beyond scalar-power temporaries:
installed native resize_bytes_meta changes storage nbytes without calling its
allocator. Native arange creates an empty tensor and grows it through resize,
so its CUDA allocation was absent from metadata pool replay. A shared resize_
Meta boundary now allocates replacement storage on growth while retaining the
old allocation until replacement, matching native CUDA lifetime. This also
covers growing out tensors. No workspace margin was added. H3 corrections
normalize noncontiguous Sage3 keys and replace a TLS row map with explicit
per-forward ownership; shared GroupNorm and nan_to_num native storage plans
are included in the pending batch.

Sustained model changes also exposed unaccounted native device growth: CUDA0
reached1MiB driver-free memory with28860MiB VMM physical storage. cuMemCreate
first failed at04:23:35, then cuModuleGetFunction failed with physical OOM at
04:23:47 and later cuDNN executions failed. No new kernel Xid was reported.
This native-code residency/accounting issue remains a release blocker under
investigation. The daemon subsequently shut down cleanly with exit0 and no
automatic restarts.

## Build 17 LTX video and residual native storage

The daemon target atd871498 built and PID459316 booted04:42:15. Its registered
CUDA inventory preloaded22,438 functions per card in3.362s/0.918s, revealing
about710MiB of additional native storage before budget sealing. Budgets became
28672MiB/13984MiB. The default build separately exposed obsolete trim-policy
cases in tools/vmm_check.cpp;452ee46 removed those deleted-policy cases and
updated remaining release checks to the current API, without compatibility.
That default-build correction has not run its standalone diagnostics.

Canonical run c2332700391445a89e0f7c0f0cce2eda returned8 validated outputs:
five SDXL images, RRDB9, background removal17 and LTX29. The LTX MP4 is640x768,
121 decoded frames at24fps,1,540,106 bytes, SHA256
df7ba914082430d561692f03815397b55c3402701cee17c5e2dc7524aedca9b9.
Its full protocol wall time was96.401s. Concurrent tagger run
a8a444129bec4550bb924d81b76460a5 passed12/12 with no tripwires.

The canonical run still failed at6 errors,263 not_run and1 interrupted, with
one CUDA-unknown tripwire. Anima denoising completed (11.263s compute), but
VAE execution failed after physical memory exhaustion. H3 DiT planning passed,
then its raw-file-sized contiguous load slot stranded a padded tail and spilled
a688,128-byte tensor. H3 now publishes its exact final base-weight layout from
Meta before auxiliary branches/factors and uses that descriptor for the slot.

LTX45 used streamed projections. Each projection created a fresh prefetcher:
its previous ring remained charged through retirement while the next claimed
another385,353,728 bytes against a one-ring plan. The text stage now explicitly
owns one shared prefetcher across video/audio and positive/negative projections;
ring sequence and copy/compute events continue across heads. Metadata replay
uses the same projection calls and retains the single declared ring.

Private native library growth remains beyond the registered runtime inventory:
cuMemCreate failed at04:43:48.795, followed by module-function load OOM. CUDA0
had28138MiB VMM physical plus288MiB external claims against28672MiB budget,
yet only1MiB driver-free. The next batch records public driver module/library
handles during boot and preloads their functions outside callbacks before the
physical measurement. NVFP4 metadata queries also use a single boot-created
BLASLt handle per device, avoiding late planner-thread native handles. Future
runtime-compiled/private loading still requires proof; no reserve constant or
runtime free-memory admission policy was added. Shutdown again completed with
exit0 and Restart=no.


## Build 18 execution window

The complete default build at87a47a89 passes, including the updated diagnostic
targets. Local startup05:00:06 completed with four runners. The extended
inventory captured501 CUDA libraries, enumerating25,228 driver functions in548
context modules on cuda0 and25,096 in522 on cuda1. Boot budgets are28560MiB
and13874MiB. Canonical run cc07f8f227fe4cae80e92d9bd5afe54d is in progress;
this checkpoint does not establish pressure safety or workload acceptance.

Run18 ended4 successful outputs,6 errors,266 not_run and2 interrupted, with
two tripwires. RRDB, background removal, SDXL0 and LTX29 passed. H3 completed
all20 diffusion steps using streaming; H3 and Anima VAE execution then failed
after physical exhaustion began05:01:16. The daemon exited cleanly with
Restart=no. This run did not exercise the H3 resident-slot correction.

Unowned device storage increased equally on both cards while cuda1 VMM remained
at34MiB, before its GPU stages began. Whole-file host pinning rose to104.8GiB;
the resulting approximately190MiB device mapping growth matches the physical
shortfall. The replacement keeps host masters pageable and uses only the
boot-preallocated shared pinned staging buffers for uploads. Source bytes are
snapshotted before return, and per-buffer completion events protect concurrent
reuse. Missing boot staging is fatal rather than a hidden pageable driver
allocation fallback. All cards now finish native preload before any card's
capacity is measured. This batch remains unbuilt and unvalidated.


## Build 19 remaining physical mapping storage

The complete build at8e662bb8 passed. Canonical run
33356e405e68473db913835f10fb892f returned5 valid images (SDXL0/2/3, RRDB9,
background removal17),6 errors,265 not_run and2 interrupted, with6 tripwires.
Concurrent tagger c2642ff02c034de1ba53004590144b3f passed12/12. H3 text and its
corrected12031MiB resident DiT load passed; Anima denoising passed. The daemon
again exited cleanly with Restart=no. Production acceptance remains open.

Pageable masters removed the large mapping drift: approximately99GiB of data
was prepared with zero model-pinning calls, and cuda0 residual growth fell
from190MiB to4MiB. Native module-handle counts alone do not establish physical
code growth. Installed NVIDIA UVM source allocates page tables through2MiB
physical pools; its leaf-table geometry matches the remaining scale, but a
temporary map/unmap warmup cannot retain fully unused pools.

The pending boot-resource batch initializes every retained staging buffer with
DMA and event completion, then establishes persistent read-only aliases over
unused arena VA. One explicitly charged physical anchor granule backs those
aliases. Real allocations replace them and released mappings restore them,
so the full address-space page-table footprint is present before budget sealing.
Existing real backing is preserved; cached allocation paths remain unchanged.
Remapping adds driver calls, which still require workload performance evidence.
Partial initialization aborts startup; failed runtime mapping restoration must
quarantine the range. The allocator integration is still being implemented;
this checkpoint is not a build or workload pass for the new mechanism.

## September 17 local restoration acceptance

The current main build completed the unchanged 278-job mixed fixture through
the real loopback API/WebSocket protocol. Run
`eecddcd8c22a4a36a0fa6e3431909b18` recorded 278 `ok` results, a valid daemon
log window and zero tripwires. Its four image workers and two video workers
kept all four configured execution lanes supplied; no global or per-model
error bound was enabled. The fixture covered 220 SDXL jobs, 24 Anima jobs,
12 LTX videos, six H3 videos with audio, ten upscales and six background
removals. Both 1024x900 SDXL requests returned exact requested dimensions.

Focused H3 run `06d93a893fc645bd9f2fd0b0c4efaed9` passed 6/6 after Conv1d planning
was made identical to PyTorch's rank-four cuDNN execution geometry, padded
model frames were trimmed to the requested duration, and pixel normalization
stopped allocating five simultaneous full-resolution float tensors. Concurrent
tagger run `78488214d9064021b90b243ae4287e0e` passed 12/12. Both evidence windows
were valid with zero tripwires.

The daemon remained active after acceptance with `Restart=no`, zero systemd
restarts, and retained free driver space on both cards. The kernel journal had
no new Xid or MMU fault. Successful native CUDA allocations no longer perform
diagnostic stack unwinding or per-allocation logging; failed public allocations
still retain the bounded call-site diagnostic. This removed a production hot
path that had limited the two-worker diagnostic run to 241 successful jobs at
its 900-second deadline.
## 2026-09-17 production-policy restoration

Live production work invalidated the previous release evidence: transient
stage claims allowed two H3 jobs and SDXL to overlap on the RTX 5090. The
restoration now keeps a per-attempt physical-card reservation through all DAG
gaps and terminal CUDA unwind, enforces `video:1` and video/image exclusion at
placement and atomic claim, and makes dispatcher openings use the same state.
H3 again hard-unloads its text encoder before the DiT resource commitment;
121-frame videos have resident-only text and DiT plans. The RTX 5080 H3 ban is
revalidated at the physical claim boundary.

Loopback real-protocol evidence after the repair:

- `38a9644c55f240f1a4a947d9a9513e7e`: two concurrent H3 plus four massive
  SDXL requests, 6/6 successful, no tripwires, no overlapping video
  reservations, no video/image reservation overlap, and every H3 stage stayed
  on `5090-1`.
- `f49f0c7e506d4d3f96d4f79fe81b5d03`: resident 121-frame H3 succeeded with no
  streaming on `5090-1`, but took 46.241 seconds and therefore failed the
  30-second release ceiling.
- `4f0d199dbbc649868eaa938bb082ca36`: four simultaneous 1536x2048 SDXL jobs
  succeeded on `5090-1` with peak reservation concurrency at least three, but
  took 22.101--25.297 seconds each and failed the 5-second ceiling.
- `aabdde4c14e74a0fa89cde7e2629e8c0`: the warm LTX case took 29.431 seconds
  and crossed between the 5090 and 5080. WS/API GPU pinning is being restored
  so the 5090-specific 18-second target can be measured honestly.
- `7040bd0f0e67437a8d7e18b479423096`: 241-frame H3 reached final video encode
  in about 81 seconds, then exposed an underdeclared 2.57 MiB audio-transfer
  scratch allocation. The encoder plan now charges CUDA audio input scratch.

The daemon remains out of production. Safety overlap is proven for this batch;
performance and the 10-second encoder-plan rerun remain release blockers.

Cross-card reservation migration retains the source card's policy row until
its final local stage claim completes. A destination reservation may coexist
during that handoff, so parallel branches cannot remove source-card video/image
exclusion or family-cap accounting while source CUDA work is still active.

Legacy live `max_concurrent` fields now project the same per-card openings used
by `slots_v2`. Durable reservations, family and video caps, queued-video drain,
and accepted-unplaced backpressure therefore produce one administrative answer
across the status and WebSocket surfaces.

Administrative placement now carries two additional production invariants.
Advertised lane occupancy counts one lane for every durable job reservation
and every additional concurrent stage claim from that same attempt, so parallel
branches cannot be offered twice. A stage requeued after an unrecoverable OOM
first excludes every lane on the failed physical card; if policy leaves no
other capable card, the scheduler drops that advisory exclusion once and
retries rather than stranding single-card families.
### September 17 administrative restoration follow-up

Live opening calculation no longer subtracts accepted work as a fleet-wide
scalar in CUDA order. Each unplaced job with no durable reservation is matched
to an opening that supports its family capabilities, model policy and explicit
pin. Demand likewise reserves only the number of compatible slots represented
by current depth, preferring less-general cards, rather than narrowing every
capable card to one demanded family. These calculations feed both `slots_v2`
and the legacy live concurrency fields.

### September 17 SDXL throughput investigation

The matched local warm baseline remains four simultaneous full 20-step
1536x2048 TXT2IMG requests, novaFurryXL_V160, CFG6, euler_a/karras, all on
5090. Run `97e69242a11641beb5d7f48697b419b2` completed 4/4 in25.288 seconds
(6.322 seconds/image). Alignment and allocation-free convolution plan matching
in3a205b50 produced24.735 seconds (6.184/image), run
`aa38560f2ae848ce87701e23a40b7cb6`. Both have valid log windows and zero
tripwires. This small difference does not establish a resolved performance
regression; the5-second aggregate acceptance ceiling still fails.

The earlier production comparison was not matched. Read-only Sucrose logs
and database establish that #32422449/#32422450 were IMG2IMG strength0.75,
16 actual denoising steps (sigma start4/20), normal scheduler, two positive
and negative conditioning chunks, and included image encoding in DENOISE_BASE.
Their stages also overlapped other requests. The fast2048-square #32426749
was IMG2IMG strength0.33 with only7 actual steps (start13/20), CFG3.5 and a
baked LoRA. Requested step count and final dimensions alone cannot establish
equivalent work. Sucrose's observed600W limit matches the local card.

Native convolution selection is being restored to the ordinary library's
INSTANT/fallback heuristics, numerical eligibility and32-byte alignment.
The sm120 engine58/63 exclusion for cuDNN>=9.23 with cuBLAS<13.6.1 was also
missing; loaded library versions now control that exclusion. These changes
are not yet validated. The initial Nsight capture contained no CUDA events
because the native residency inventory used an exclusive CUPTI subscription;
its subscription now permits concurrent profiler subscribers without disabling
inventory or allocator safety. Build and real workload evidence are pending.

The SDXL investigation is recorded in `docs/performance/SDXL_20260917.md`.
The copied Sucrose executable also takes about 6.5 seconds/image on the same
full-step local workload. The three cited production IMG2IMG requests all
specified 20 steps; 16 and 7 describe strength-truncated sampler schedules.
These examples do not establish the cause of production's performance advantage
or characterize all production SDXL. A matched comparison of the owner's
20–40-step workload remains outstanding. This does not waive the performance target. Current sustained real
protocol runs on 44fe1a0d completed 12/12 production-shaped IMG2IMG requests
at 5.321 seconds/image and 16/16 full-step TXT2IMG requests at 6.040. Both had
zero tripwires and passed placement/concurrency/status/output assertions, but
both failed the 5-second throughput ceiling. Individual latencies are recorded
separately. The new native profile captured 214,063 kernels without loss;
Nsight's legacy subscriber still cannot coexist, so the INI-controlled native
collector supplies the evidence. Plain VAE encode metadata now uses exact,
request-independent bounded templates; original configuration remains intact.
The local test daemon is stopped and automatic service restarting stays off.

September 17 follow-up implementation batch (acceptance pending):
- SDXL GEGLU combines exact GELU and multiplication while preserving the stored
  low-precision intermediate rounding; a native parity target accompanies it.
- Upscaler preparation inspects PTH geometry first, reserves source and final
  representation together, deduplicates source storages, and converts directly
  into a retained final slab. Metadata construction removes large placeholder
  allocations in upscaler, background removal and tagger preparation.
- Deferred host preparation may retry when its exact formerly missing model has
  become resident; that retry does not bypass the physical capacity checks.
- H3 VAE metadata uses requested output frames, including in its cache key.
  Text-loader telemetry distinguishes INT8 ConvRot from NVFP4.
- LoRA worker threads scope OpenMP/MKL limits locally instead of changing ATen's
  process-wide thread setting during unrelated work.
- Production TXT2IMG inspection found <=1MP base geometry in the bounded latest
  10,000 Sucrose rows. Large final outputs use separate hires stages; for example
  #32426931 requests 20 base steps at 768x1024 and 15 hires steps at strength0.33,
  resulting in 1536x2048. The bot supplies RealESRGAN_x2plus when no upscaler is
  specified. A separate fixture preserves that stage structure; full-resolution
  stress requirements remain unchanged. It uses synthetic prompts with explicit
  conditioning chunks, not copied user prompts.
- Previous warm H3 timing used cached text and enabled FBCache. Fresh prompts
  and explicit production quality settings remain separate unproven coverage;
  cached results must not stand in for these cases.
Build and real-daemon validation of this batch are in progress. No release gate
has been marked complete from source inspection alone. Original INI untouched.

### September 17 consolidated acceptance and follow-up

The daemon completed the sequential video matrix, then shut down cleanly by
SIGTERM at 21:17:35 UTC; automatic systemd restarting remains disabled. Original
INI is unchanged. Local acceptance used a separate loopback-address copy.

Real-protocol evidence under /tmp/foxburrow-acceptance-20260917/runs:
- 44792ca36625406595f4aba5118b0d78: 12/12 warm SDXL hires requests completed
  in 44.368 seconds, 3.697 seconds/image. Four workers, 768x1024 base at 20
  steps, 1536x2048 final output, RealESRGAN x2, 15 hires steps at strength0.33.
  Individual delivery latency was 10.418–15.580 seconds. Placement, overlapping
  denoising, status, reservations and output assertions passed; zero tripwires.
- 6323610cd62e429584ade7f981a1d758: corresponding cold four-job cohort was
  correct but took 32.206 seconds (8.052/image). Two final VAE stages selected
  small tiles and took approximately 11 seconds each. This remains a blocker.
- 4efe349d9a684803a992d87bc31092f6: all 12 H3/LTX outputs completed correctly
  with zero tripwires. Two fresh-prompt five-second H3 requests took 57.869
  and 44.892 seconds, failing the 30-second gate. Cached-prompt success does
  not satisfy fresh-prompt acceptance. Full timings remain in run artifacts.
- 3748c94f289b4bd9a8812255eaaf3e71: utility batch failed JTP-3 CPU binding
  from metadata tensors; remaining utility coverage is not established.
- Native fused-GEGLU parity checks passed on both GPUs. This proves only the
  operator parity, not whole-system readiness.

Next coherent source batch, not yet built or workload-proven: one shared host
capacity domain across retention pools; funded preparation fairness; H3 text
weights in one declared allocation with load scratch traced separately; owned
text-cache snapshots; conservative VAE cost fitting when observations cannot
separate arithmetic from repeated operators; metadata-safe tagger binding;
attempt-scoped cancellation coordinated with the local bot. Strict WebSocket
cancellation requires an epoch or explicit operator current-attempt scope.
Remote bot deployment remains unauthorized and unchanged; coordinated bot
support is a prerequisite before that protocol change can serve production.

Sucrose uses an NVFP4 AWQ H3 text encoder, while the preserved local INI selects
INT8 ConvRot. These are different representations and must be recorded as such.
No configuration or precision change is implied by a matched comparison.
Universal streaming, pressure progression, lifecycle/recovery, bot integration
and broad performance acceptance remain open; no release claim is made.

Build3 acceptance follow-up (daemon source24740997 plus H3 load telemetry):
- Build passed. Original INI remains untouched; local service Restart=no and
  NRestarts=0. Updated local bot cancellation code a0fd346d built and pushed,
  but no remote bot deployment occurred.
- Utility run24dc847e40eb4a6a83df46b74cd55a16 passed4/4: JTP-3,
  background removal, upscaler and Anima. Output/status/reservation assertions
  passed; zero workload tripwires. Driver context-query diagnostics remain
  under investigation, so this is not a blanket error-free claim.
- Cold hires run47bdafb207e74830915dcf13d7add55f completed4/4 correctly,
  improved to25.177s total/6.294s per image, still above5s. Last two final VAE
  stages selected tiling while two untiled peers were active; completion-aware
  cost comparison remains needed.
- H3 runab3f8972b44b4adaa4ac64eb8d98a9ad was deliberately cancelled after
  its first text stage because DiT admission stalled. Packed INT8 TE loading
  took6.825s and encoding0.275s, but retiring its model left the empty25.9GiB
  slot physically charged. No DiT started. The next source batch reaps empty
  slots after exact owner retirement through existing CUDA vacate fences.
  The interrupted run is failed evidence, not a successful performance result.
- Additional pending fixes remove job-held incomplete SDXL prerequisites,
  defer exact conversions until their actual publication, expose host-copy
  and H2D submission time, and capture bounded context-query caller stacks.
  Resident/streamed Anima and SDXL integration is proceeding as a coherent
  implementation batch; source completion does not establish acceptance.

### September 17: build-4 acceptance and next source batch

Build-4 (d348bc66) linked successfully and is serving only the existing loopback
acceptance overlay; the original INI remains unchanged. Run
`7ab766355abf455c8549aec95538b80d` has completed the first nine H3 cases without
execution/output failures. Cached 5s returned in 27.963s; fresh 5s returned in
46.166/57.662s and fail the <=30s gate. Cached 10s returned in 60.251–66.685s;
first fresh 10s returned in 72.015s. The full report is pending.

Staging counters at 151.77 GiB showed 63.719s CPU-copy wall versus 0.263s CUDA
submission and 0.038s event wait. The compiled staging translation unit lacks
-fopenmp, and the installed ATen parallel_for header consequently executes its
serial fallback. Replaced that helper with persistent bounded NUMA-local workers
using the existing INI worker count, including partitioning large individual
chunks. Buffer acquisition no longer holds partial waves while waiting for
additional buffers. DMA completion ownership and submission order are preserved.
This source is not yet built or performance-validated.

The same unbuilt batch adds shared CLIP block streaming, prompt-chunk upload
accounting, protected sessions and parity fixtures; bounded/coalesced exact SDXL
denoise plan reuse and timing; corrected VAE operation flags in template keys.
SDXL VAE streaming implementation is ongoing, not complete. Startup driver-201
backtraces identified the runner CUDAGuard querying before cudaSetDevice; source
now establishes the context first. Other driver diagnostics remain under review.

The actual local C# bot integration executable builds cleanly and has an isolated
loopback MariaDB schema prepared; its real submission/cancellation/persistence
roundtrip remains to run after video timing finishes. No remote modifications.

The next source batch also publishes LTX capture pools and static graph I/O as
independently reclaimable exact-identity residency, retaining funded allocation
generations and refusing eviction during active use. Capture geometry includes
shape/stride/dtype/fps/conditioning; mismatches retire the old capture.

Retired vacant durable slots can now split/join in place across layout changes.
Only the exact incoming prefix is funded; any tail remains uncharged vacant VA.
Every donor must be unfunded, unpinned, unfenced and mapped for the new prefix;
new allocation/slot generations prevent false old sharing. This targets expensive
H3 TE/DiT remapping without special casing either component. Neither mechanism
has been built or exercised yet.

Build-4 video batch completed 14/14 correct outputs, zero scoped tripwires,
overall FAIL solely for two fresh five-second timing limits. Full table is in
docs/performance/H3_20260917.md.

Actual C# bot integration passed in isolated local run
`/tmp/foxburrow-bot-acceptance-20260917/runs/20260918-030229-7073412`: job
178970055009600 saved a 768x1024 20-step SDXL image and four nonzero GPU timing
rows; an old epoch cancellation did not stop it. Job178970055009601 received a
real daemon cancellation after the actual worker sent its current epoch. Worker
cleanup completed. Earlier harness attempts lacked normal FoxContext setup and
current date partitions; the harness now invokes normal context/partition setup.
This proves the actual worker/protocol/persistence paths, not all scheduler or
external delivery behavior. Remote bot remains unchanged.

Additional next-batch source: offline events retain the affected attempt owners
from the transition rather than sampling after asynchronous delivery/recovery;
assignment rechecks card power under the queue lock. H3 adaLN casts now occur
only for consumed modulation components, preserving arithmetic and precision.
Planner bootstrap now establishes a missing CUDA context before device-guard
queries, resolving the second identified driver-201 backtrace source.

Build-4 lifecycle run `d33d74da564d41e39804150c7af3e199` PASSED: cancellation
at accepted, LOAD_CHECKPOINT, TEXT_ENCODE, DENOISE_BASE, VAE_DECODE; reconnect
with actual current-epoch cancellation; retired-attempt resubmission rejection;
old-epoch and bare WebSocket cancellation rejection; old-epoch REST409; all five
replacement generations and an independent follow-up completed. No scoped
tripwires or reservation imbalance. This does not prove GPU fault recovery.

Current source work is SDXL VAE prepared-host binding/streaming. Build-4 40-step
hires acceptance is running while that coherent batch finishes.

Consolidated next batch source ready: SDXL VAE now binds funded prepared CPU
weights directly, removes GPU-to-host capture and whole-checkpoint retention,
and supports shared block streaming for encode/decode with protected sessions.
Plans enumerate resident/streamed spatial variants and price each actual tile
batch forward. Added VAE parity fixtures. Staging workers now roll back boot
resources and contain affinity setup exceptions on startup failure. Unbuilt.

Build-4 40-step massive hires run `fed19f5709c94f0daf6abf7f4dd68419` completed
4/4 correct outputs, zero scoped tripwires, but FAILED throughput: 29.103s cohort,
7.276s/image, individual latency27.457–29.093s. Geometry1024x1024 base40steps,
2048x2048 hires15steps at strength0.33. Original INI fp8=false was preserved.

Known remaining host-law gaps from source audit: compound prerequisite A+B can
exceed the total physical host domain even if each separately fits, producing
retry churn; individual oversized masters need a smaller bounded preparation
representation. CPU image/auxiliary metadata allocations need broader explicit
accounting. Existing working sets fit this host, but that does not prove the
universal host admission requirement. No capacity bypass was introduced.

### Host admission continuation: complete preparation transactions

Status: design only. The unified physical host ledger and funded slabs are
implemented, but universal host admission is not proven. Neither a 64 GiB nor
a 264 GiB successful workload establishes the missing mechanisms below.

The concrete compound failure is preparation holding prerequisite A while it
reserves B. Each allocation can fit independently although their simultaneous
minimum exceeds the domain. Refusal unwinds A into the idle cache. The scheduler
currently asks `can_admit(B)`, which can quote eviction of A, then retries the
producer that reacquires A before requesting B again. The retry tests the wrong
unit of work. Relevant paths are `ModelPool::reserve_host`, scheduler
`HostDeferred`, `Dispatcher::prepare_generate_stage_host` (multiple sources),
and final SDXL checkpoint/LoRA/representation preparation.

Implementation stages:

1. Describe the complete CPU preparation transaction before allocating. Resolve
   exact source versions, representation/dtype keys, reusable physical allocation
   IDs, missing outputs, dependencies and scratch concurrency. Compute peak
   storage from the dependency lifetime graph: retained prerequisites plus live
   produced outputs plus concurrently live scratch. Do not sum unrelated peaks
   or count a shared source once per consumer. Metadata inspection must not read
   whole weight payloads merely to construct this plan.
2. Admit that transaction through the existing HostLedger and fair ticket queue.
   Revalidate selected cache generations/owners under the same domain lock.
   One reservation funds the missing peak; nested source, conversion and bake
   producers split this credit into the existing physical slab claims instead
   of independently reserving the same bytes. Producer single-flight ownership
   and dependency ordering must prevent cyclic waits between transactions.
   Join an already funded producer without promising its output twice.
3. Keep pending scratch charged until actual scratch destruction. Published
   storage retains its physical claim independently of transaction completion,
   cache membership, asynchronous consumers and cancellation. Free transaction
   buffers can return credit to the transaction for reuse; the domain sees
   exactly the sum of still-pending capacity and live bound allocations.
   Release temporary prerequisite holds before deferring a refused transaction.
4. Store complete transaction feasibility in deferred preparation, including
   exact representation-publication predicates. Reconsider after relevant
   capacity/publication changes, not a heartbeat that repeats the same partial
   read. A plan whose minimum exceeds total capacity must choose a smaller
   supported representation; eviction and retry cannot fix that inequality.
   Global generation alone is a wakeup hint, never proof that the plan fits.

There are two distinct representation reductions, and finishing the first does
not finish the second:

- Avoidable raw-source duplication: SDXL checkpoint loading currently reserves
  `source_bytes + master_bytes`; generic ModelSource preparation retains the
  selected raw source plus converted representations. Add selected-range reads
  directly into final funded component layouts, with bounded conversion scratch
  and exact packed/integer/float handling. Preserve immutable content identity
  across reads and concurrent consumers. Unchanged source views still need real
  leases; do not refund a source while a view points into it. This can allow a
  final master that fits the domain to prepare without a second complete copy.
- Final master larger than the domain: a whole `Weights` bag still cannot fit.
  Implement a shared block/range host source with bounded CPU preparation
  windows. Fund exact host windows, conversion scratch, transport slots and
  overlapped consumers in the same domain. Dedicated CPU preparation supplies
  windows; GPU lanes never perform cold disk reads. Each window stays owned
  through H2D completion and all consumers before reuse. Existing GPU streaming
  alone is insufficient because its current source is a complete host master.
  Oversized individual tensors require row/range windows too. Preserve requested
  precision and arithmetic; no silent quantization or geometry reduction.

Immediate-family migration scope:

- SDXL: selected checkpoint components, clean/baked LoRA dependencies, FP8
  representation, CLIP and VAE dtype conversions, and prepared image inputs.
- Anima: selected Qwen/DiT/VAE sources, text LoRA factors and DiT baking.
- H3: TE and DiT phase-specific sources plus DiT branch/adapter/curve inputs;
  preserve complete TE release before DiT and the 5080 prohibition.
- LTX: Gemma/projection/connectors, gathered text inputs and DiT/VAE sources.
- Tagger/background removal: raw selected source plus target-dtype aliases;
  image decode/transform scratch must enter the same preparation accounting.
- Upscaler: pickle backing storages plus final channels-last representation;
  bounded range decoding must preserve shared-storage aliases and offsets.

Acceptance must exercise a domain where each prerequisite individually fits
but their old compound peak does not, cold conversion where final storage fits
but raw+final does not, and a final master exceeding the domain. Use real daemon
jobs, exact content/precision, cancellation and concurrent families. Prove
bounded forward progress, output validity, physical peak conservation and no
repeated source rereads/recovery loop. A deterministic refusal, an indefinite
wait or a larger configured domain is not passing admission evidence.

### Build 5 acceptance and following implementation batch

Build5 completed at revision2f4f712a (two strict compilation declarations fixed);
original INI remains intact and the daemon uses the existing loopback overlay.
Build4 shut down politely with no active jobs and systemd remains inactive,
Restart=no, NRestarts=0. Build5 initial 40-step1024²→2048² cohort
`73efabd7f74642f5971542292347acec` produced4/4 correct results and zero scoped
tripwires, but throughput FAILED8.996s/image (35.984s cohort, cold).

Found a real streaming cost defect: tiled metadata replay compresses repeated
forwards, while the VAE streaming plan counted those compressed calls instead
of all actual tile groups (25 actual calls priced as2). Next source preserves
additive exact forward counts, adds geometry-derived tile-grid candidates
(including efficient intermediate edges omitted by halving), and moves VAE
template building outside the shared cache mutex with per-key coalescing.

Build5 H3run `0335c128a0c548a3bf896bebdbf979d4` is ongoing. First5s cached
returned28.190s; fresh5s returned35.539/36.440s, improved from46.166/57.662s
but still FAIL. Staging at52.58GiB showed4.773s CPU copying,1.413s submission
and1.870s DMA waiting; the previous build needed63.719s CPU copying at151.77GiB.
The log confirms TE→DiT mapped-slot recarving with zero driver calls.

Next source packs H3 video/audio VAE weights into exact declared resident slots
while tracing load scratch and preserving existing precision. H3 metadata keys
now include FPS (required by the <=5s resident-only rule), exact scalar precision,
model label and runtime operator/streaming/cache settings. Independent H3 plans
coalesce by key without holding a process-wide mutex through metadata replay.
These changes have not been built or tested yet.

Anima QwenImageVAE source now uses shared branch-specific block streaming from
its funded prepared FP32 weights, with exclusive stage sessions and exact tiled
forward accounting. Existing image-only T=1 behavior is preserved. Generic
ComponentModel no longer attributes unrelated card-wide allocation deltas to
registered fully-Meta streamed shells; opaque allocation accounting remains
unchanged. Added Anima VAE parity fixtures; all parity still pending.

Parity overlays under `/tmp/foxburrow-acceptance-20260917/parity` preserve the
local loopback listener and original INI remains untouched. Combined-streamed
overlay selects sdxl_unet,sdxl_clip,sdxl_vae,anima_dit,anima_vae. Resident baseline
is ordinary policy, not a force-resident switch: verifier must reject it if the
planner actually streams. Corrected VAE fixture includes actual ESRGAN hires
encode, expected output geometry and latent-unit tile64 for tiled encode.

Host transaction implementation follow-up (source only; unbuilt/unproven):

- `ModelPool::Transaction` now reserves one physical-domain promise and lets
  nested source producers split it into ordinary allocation claims. Global
  pending bytes are not charged twice; per-pool attribution follows each claim.
- Generic generation source preparation admits its complete selected file and
  conversion set before reading payloads. Quotes deduplicate shared live files
  and their physical allocations. Deferred predicates retain metadata only and
  re-evaluate the complete set; selected-range sizing uses retained headers.
- Anima derived preparation and LTX post-source work preserve whole-source
  feasibility when deferring. An exact already-published derived output receives
  warm credit while its owner remains held through that quote. The scheduler
  does not bypass this predicate merely because one sub-result appeared.
- SDXL checkpoint loading replaces its whole raw selected-file copy with reusable
  funded per-worker read windows. The actual reservation is final component
  layouts plus each worker's largest assigned raw tensor. Reads use one verified
  descriptor, preserve original integer/float representation, account disk IO,
  and validate the source version before component publication.

These changes do not finish host admission. Derived outputs still need their
peak composed into the first reservation, especially the full SDXL LoRA/FP8/VAE
transaction. Generic ModelSource still stores raw+converted representations.
SDXL read windows presently hold individual tensors, so oversized individual
raw tensors still require subdivision. A final host master exceeding the domain
still requires windowed consumption rather than a complete `Weights` bag.
No host guarantee is marked passed from these source changes.

Build5 video completed14/14 outputs, scoped tripwires0, FAIL for fresh5s only.
Full timing table is recorded in docs/performance/H3_20260917.md. The idle local
daemon received polite SIGTERM before the next consolidated build.

Independent metadata review additionally found equal total token counts do not
guarantee equal H3 image patch grids or embedding-piece shapes. The next source
key includes exact prepared text/image/pack structure without retaining storage.
H3 geometry currently fixesFPS24; explicit FPS keying preserves the resident
policy dependency rather than relying on that implementation constant.

Build6 is compiling the coherent source batch through cc4e1b00. Shared stage
plans now declare mandatory absent component subkinds: H3 text cache misses
retire prior DiT residency; DiT claims retire all H3 text residency. Mandatory
retirement is priced, pinned conflicts defer, and claims revalidate/settle
retirement before physical admission. Embedding-cache hits preserve warm DiT.
The existing whole-video exclusive reservation prevents conflicting phases
from entering between checks. Workload proof remains pending.

Build6 (7b4f9567) compiled and linked successfully after fixing const ModuleList
access in QwenImageVAE. Original INI remains unchanged; acceptance copy differs
only in listener127.0.0.1. Daemon SHA is captured under the existing acceptance
directory. Cold40-step hires run8e787abae49c46a188649885ad190cc5 returned4/4
valid images, zero scoped tripwires, but FAILED11.260s/image (45.038s cohort).
All four hires UNets chose streaming, generating about100GiB H2D. Exact tile
forward counts were correct; this is a separate plan-selection regression.

Next source replaces largest-tensor CPU read windows with INI-chunk-bounded
conversion, reading matching dtypes directly into funded final master storage.
Preparation can reduce reader concurrency and then window size through finite
admission attempts before payload reads. Whole final masters still need to fit;
this does not implement masters exceeding the host domain. Independent source
review passed. No workload or compilation of these new changes yet.

Derived host promise follow-up (source only; not yet compiled or exercised):

- Transaction claims now return retired temporary storage to the nearest active
  enclosing promise. Persistent slabs stay physically charged after the promise
  ends; unused pending credit is refunded at scope exit. Domain totals remain
  authoritative while per-pool attribution follows each split claim.
- SDXL metadata planning exposes the exact sequential LoRA destination/scratch
  peak and FP8 conversion plan. A single promise spans LoRA baking, embedded VAE
  conversion, and FP8 publication. Already cached VAE/FP8 owners receive credit
  and remain held through admission. External VAE is prepared as a source
  prerequisite before this derived promise; no partial job hold is published.
- Initial clean checkpoint, LoRA, and external VAE source acquisition is still
  outside this promise. Metadata-only deferred feasibility must compose those
  prerequisites with derived outputs to eliminate all retry churn. Anima still
  needs derived planning before its source-batch reservation. Final host masters
  larger than the physical domain require a bounded source provider. These are
  explicit unfinished requirements, not waived by large configured host pools.

### Continuation: final host representation larger than the host domain

INCOMPLETE, NOT ACCEPTANCE EVIDENCE. Bounded source conversion reduces scratch;
current execution still retains whole final `Weights` masters. A representation
larger than its configured physical host domain therefore remains unsupported.

The next shared mechanism is an immutable `HostBlockSource` descriptor and an
owned `HostBlockLease`. A resident provider references existing funded weights;
a bounded provider reads only an exact block's source ranges on the existing CPU
preparation executor, converts directly into funded rolling slots, and publishes
an immutable lease. Both feed the same GPU block executor. GPU lanes may await a
prepared lease but must never reopen, stat, hash, read or convert source files.
The immutable manifest includes source file version, tensor names/shapes/dtypes,
representation identity, exact block offsets and conversion-window peak.
Replacement between block reads must fail explicitly rather than mix versions.

Reserve the complete rolling window before payload reads. Every destination and
conversion allocation retains its actual host-ledger claim; fixed slots cannot
be reused until all lease/tensor users and their H2D completion obligations have
retired. Cancellation stops publication and drains background ownership safely.
Do not admit each block independently while holding an unfunded predecessor:
that can deadlock or exceed the domain. Prefer full host residency when it fits.
CPU paging and GPU block streaming are independent: an incrementally prepared
source can also fill a resident GPU model when its complete device layout fits.

Initial integration targets plain SDXL with unchanged precision. Descriptor-based
shape construction must replace eager whole-UNet preparation; streamed loader
closures must not capture every source tensor. Packed formats, baked factors,
Anima, H3, LTX and utility engines need exact block recipes before this is called
universal support. A minimum executable block plus scratch larger than the host
domain must fail explicit admission; it cannot bypass accounting.

Required real-daemon proof: use a local acceptance INI whose host domain is below
the real SDXL final UNet size but above the exact rolling-window peak (roughly
3 GiB for the current 4.8 GiB plain model, subject to manifest calculation).
Generate actual 20-step 256-square images, then overlapping work and cancellation
mid-preparation. Require correct artifacts, domain high-water at/below the INI
limit, block lease/read/release telemetry, zero GPU-lane source reads and drained
attempt claims. Replace only a local source copy between reads and require an
explicit version failure or continued use of the captured immutable version.
No operating-system OOM is needed to demonstrate this requirement. No such
workload has passed yet; the provider is initially being implemented in separate
files while the preceding performance batch is built and measured.

Build6 video run46efc8f06c414e4c972027dbcb41315d completed14/14 valid
outputs, zero scoped tripwires. Fresh5s request-to-result38.089/37.446s FAIL.
Packed VAE loads are smaller, but stale same-layout vacancies bypassed generic
recarving; the reviewed next batch fixes that fallback. Actual timing table
is in docs/performance/H3_20260917.md. Daemon drained and SIGTERM requested
before consolidated build7. LTX VAE transfer cost telemetry exposed a separate
~1e12ms anomaly under investigation before that build.

Build7 run8d146950e0a145cc9b71c535c7621119 failed4/4 at SDXL text encoding:
reduction workspace absent from committed plan. No denoising ran. Investigation
found Ninja recorded zero header dependencies for four CUDA objects last built
at15:22: reduction_plan, ltx_pixel_norm, sage_attention and sage3_glue. They
therefore survived StageResourcePlan layout changes. A stale reduction object
reads wrong field offsets; stale planning helpers can also write wrong offsets,
consistent with the build6 LTX transfer-cost anomaly. Prior outputs/timings
remain recorded observations but do not prove correctness of the mixed build.

Build8 at5e31d454 recompiles all four explicitly cleaned objects and adds an
always-run dependency guard after the core target, before daemon linking. The
guard rejects zero-dependency CUDA objects rather than accepting a silently
stale incremental build. Build8 also includes the reviewed generic source
recipe API boundary; Anima/provider integration remains unimplemented.
Daemon7 shut down politely before rebuilding; systemd restart remains disabled.

Build8 compiled successfully at5e31d454. The dependency guard now also rejects
missing records, and all four rebuilt objects track both resource/operator
plan headers. Runtime runb0ad856633f44132b1070f217e824a6c completed4/4 SDXL
40-step 1024-square ->2048-square hires jobs with valid outputs and zero
scoped tripwires. FAIL throughput9.460s/image,37.842s cohort; individual
35.934–37.842s. All hires UNets selected resident execution; total observed
H2D7.6GiB instead of the prior roughly100GiB. Base denoising overlaps four
lanes for roughly14.4s, hires roughly8.5s. This fixes excessive UNet streaming
but does not meet performance acceptance. Resident/streamed parity is next.

Next source batch narrows H3 audio/video decode metadata identity to actual
latent layout, VAE version, model retention label, workspace/operator policy
and video output frame cropping. Prompt/sampler/DiT factor changes cannot alter
these decode graphs. Text, image encode and DiT keep their full exact keys.
This source change is not part of build8 and has not been runtime validated.

The next source checkpoint integrates HostBlockSource into the shared block
executor and adds the bounded CPU read queue and plain SDXL descriptor adapter.
The plain checkpoint omission/selection and resource-plan manifest path remain
unwired; this does not yet enable a model larger than its host domain. Anima
source+derived preparation now uses the generic compound transaction, including
metadata-first LoRA factor reconstruction. These changes are unbuilt/unvalidated.

Build8 parity baseline c2ba5fcf3e904bf6bdfe7691b649a715 passed its first two
SDXL cases, then failed DeepCache interval3/branch1 at768x1024,20stepsCFG6:
workspace budget478150656, used473286144, next allocation7864320 exceeded
remaining4864512. No further parity runs were attempted. Exact metadata versus
physical pool allocation is under investigation; no arbitrary padding applied.
The acceptance tripwire now explicitly catches committed-plan overflows/missing
workspace even if future retry handling masks their terminal outcome.
Build8 video suite b81a89016fe24ed2b8e8b1490dfbab27 remains in progress.

DeepCache root cause is now established from the same run: metadata logged
branch_id=0 twice, execution logged branch_id=1. The HTTP cache_branch sentinel
was unresolved during replay and clamped to zero; pipeline preparation later
applied INI cache_branch_id=1. Shared Dispatcher::apply_generate_defaults now
runs before stage metadata and execution. Fixture API spelling corrected from
ignored cache_branch_id to cache_branch, with omitted-default and explicit0/2
cases. No extra diagnostic workload needed after this direct evidence.

Placement telemetry also called selection_for on every lane after selection,
replaying metadata on pinned-out and forbidden cards just to print warmth. It
now reads only selections already computed by the gated candidate loop. This
removes duplicated cold metadata work and CUDA planning on forbidden devices;
counts are correctly labelled lanes. Both fixes await the consolidated build.

LTX text preparation now plans exact gathered embeddings/masks after a small
funded tokenizer-only preflight, then funds the full source and gathered output
in one transaction. Gathered output uses a pooled content identity and retains
its physical lease through result aliases. CPU image/preprocessing and parsed
tokenizer containers remain separate unfinished accounting work.

Build8 video runb81a89016fe24ed2b8e8b1490dfbab27 finished14/14 valid,
zero scoped tripwires, FAIL fresh5s35.460/40.214s. Exact request/result
seconds by index0..13:42.258,28.014,35.460,40.214,61.541,59.517,59.432,
61.620,64.484,67.847,22.797,7.802,8.956,8.289. Cold warmups0/4/10 are
retained and identified separately. LTX VAE transfer cost is now327.706ms
with1384.944MiB initial H2D, not the prior mixed-ABI trillion-ms anomaly.
Daemon1734310 received SIGTERM only after active_jobs was empty and logged
shutdown complete at23:25:14.754. No further build8 parity run is needed
before the established default-resolution correction is built.

### Plain SDXL bounded host source: build9 source checkpoint

The descriptor/resource-plan and preparation paths are now wired for plain
SDXL with no LoRA and explicitly configured `fp8_enabled=false`. When the
converted UNet alone exceeds the configured physical host domain, preparation
loads only CLIP/VAE components under a distinct checkpoint selection key and
retains an immutable versioned UNet descriptor. It does not publish placeholder
weights or persist its descriptor commitment as a normal component payload.
The same block provider feeds resident GPU materialisation and streamed GPU
execution; disk reads run on the bounded CPU preparation executor.

One derived transaction funds VAE preparation plus the complete block window.
Admission tries two slots with the configured conversion chunk, then one slot,
then one slot with the smallest legal conversion window. Tensor aliases retain
slot ownership through H2D fences. Unique future results and releasing the
producer's direct slot hold before publication prevent premature readiness from
leaving a physically completed single-slot request spuriously busy.
`[host-block-source]` reports attempt, represented bytes, admitted window bytes,
slot count and physical host limit for real-daemon acceptance.

This source checkpoint is unbuilt and has no oversized-domain execution proof.
Acceptance must compare deterministic real SDXL outputs in a normal host domain
and a smaller domain than its UNet, observe the admitted bounded source, verify
single-slot operation, cancellation/replacement and post-run host-ledger release.
No CPU/GPU OOM may be used as admission feedback. FP8 and LoRA transformed block
sources, other families, combined prerequisite-plus-UNet overflow when UNet alone
fits, and a single block too large for the remaining domain remain incomplete.

Build9 source checkpoint enables the bounded plain SDXL UNet source when
its represented size exceeds the physical host domain: no LoRA and configured
FP8 disabled only. Conditioning-only checkpoint identity omits full UNet
reads/storage. Exact descriptor drives unchanged UNet kernels, resident upload
and GPU streaming. Admission tries two windows, one window, then the minimum
conversion window before payload reads. Unique futures move ownership out of
producer state; the producer releases its direct slot hold before publication
to avoid a false slot-exhaustion race. Independent source review passed these
funding/lifetime corrections; build and real bounded-domain proof remain open.
All C++ writers are frozen for the consolidated build.

Build9 completed successfully at7586d654 after fixing Anima physical
materialization through the mutable resident handle (header metadata remains
const). Shared copy telemetry reports worker CPU time, minor/major faults and
queue delay. Daemon started on existing loopback overlay; original INI remains
unchanged. Parity fixtures now alternate lanes0/1 rather than pinning all work
to lane0, so the required two-session overlap can actually be exercised.
All source writers thawed after binary/SHA capture; no live rebuilds during
GPU acceptance. First workload is the14-case CLIP baseline with DeepCache
default/explicit branch variants, then video/paired streaming/host-domain gates.

Build9 CLIP resident baseline70e7ea286a0e4725b98f2f8d8d7411fa PASS14/14,
zero tripwires, including configured DeepCache branch, explicit branches0/2,
long prompts, clean/no-CFG and baked LoRA. This validates the effective-default
correction against its former failure. Streaming comparison is still pending.
Video build9 is running with host-copy counters enabled.

Build9 video 22aed370de634b19bc86ee31d4905574 returned14/14 valid outputs with zero
scoped tripwires, but FAIL fresh five-second H3 at32.507/34.038s.
Request/result seconds in case order0..13: 41.690,28.126,32.507,34.038,60.692,59.353,58.024,59.914,60.380,63.871,22.556,7.592,7.703,5.940.
Ten-second H3 and measured LTX cases passed their timing assertions.
The same binary now runs the full-host baseline for bounded-source parity.
The next source batch includes shared component demand pricing (f6c3ce73),
physical video-concurrency-sized NVENC pools, text-only H3 encoder component
selection, full SDXL host recipe composition, and funded image preparation.
These source changes have no build or workload proof yet.

### Pending native video capacity and H3 text-only shape checkpoint

The next source batch sizes retained NVENC sessions from eligible encoding lanes
capped by the physical card's configured video concurrency. Build 9 retained four
4096x4096 sessions on the 5090 despite video:1. Both H3 and LTX retire the session
synchronously before the encode stage finishes, while the whole-job card
reservation remains held. GPU policy reload now rejects concurrency or newly
enabled video cards that exceed the boot-initialized native session capacity.
This removes unused sessions rather than discounting their measured allocation;
actual recovered VRAM and performance remain unmeasured until the next boot.
Implementation: main.cpp, video_encoder.hpp/.cpp, and the dispatcher GPU-policy
reload preflight. Independent source review passed; no new workload ran yet.

For H3, immutable prepared conditioning now selects a text-only encoder shell
when its image list is empty. Runtime and metadata replay omit the registered
vision tower in that shape, and the shared component identity distinguishes
text-only/image-conditioned and resident/streamed representations. The full
vision tower remains mandatory for image conditioning; encode rejects an image
on a text-only shell. Source weights, quantization and text arithmetic are
unchanged. The omitted original INT8 ConvRot checkpoint vision tensors total
1135.381 MiB. The exact acquired encoder payload retires before DiT admission;
shared mandatory phase exclusions remain in force.
Implementation: minimax_h3_text.hpp/.cpp, minimax_h3_pipeline.hpp/.cpp, and
h3_resource_plan.cpp. This source is unbuilt/unvalidated. The separate
fb_release_h3_vision.jsonl fixture sends a real PNG through img2img and must prove
the full vision path; existing fourteen-job timing fixtures remain unchanged.

Build 9 video 22aed370de634b19bc86ee31d4905574 completed 14 valid outputs with zero
tripwires; fresh 5s 32.507/34.038s still fail 30s. All three resident TE uploads
showed 2.203–2.232s CPU-copy wall and 7.486–7.543s summed worker CPU for 25.28 GiB,
with 1–3 minor faults, zero major faults, and 3.9–7.4ms queue delay. The severe
build 8 CPU-copy outlier did not recur, so no speculative NUMA/priority change
was made. Whole-run copy telemetry: 28.977s caller wall, 84.643s worker CPU,
3106 minor/0 major faults and 313.6ms queue delay. Read-only 1Hz observations are
stored at /tmp/foxburrow-acceptance-20260917/video9-copy-observer.jsonl.

Build9 plain SDXL bounded-host proof: normal-domain baseline
2d80c19780aa4a9d8ebe0cac5bd31967,4GiB a2eb82bd66994129a84cb05caeca271e,
3GiB01d4e2dab3e14a4e902ead65540a5580 each passed4/4 real daemon jobs,
zero tripwires. verify_host_blocks.py found exact decoded-pixel parity for
both bounded runs against the baseline; all used resident GPU denoising.
Actual UNet represented bytes5,134,932,992 exceeded both physical host domains.
4GiB chose2 funded slots,3GiB required and observed1 slot. Domain sampling
remained within capacity; post-3GiB idle telemetry was2,137,366,272 resident
bytes with zero pending. All restarts followed empty active_jobs and clean
SIGTERM exit; original INI unchanged. This closes only plain untransformed
SDXL source proof, not FP8/LoRA paging, other families, GPU-streamed paging,
source replacement or cancellation while block reads are in flight.

Build9 resident parity baselines passed with zero scoped tripwires:
SDXL VAE7136fcee97554c899dded8927c54c661 (8/8),
Anima VAE2c84434465794ca595022aca3dfe0de8 (10/10),
Anima DiTabfe8307e7fa4000b05750c85b1c7754 (8/8).
The VAE verifier confirmed actual resident execution and fixed requested
tile geometry in both VAE baselines. CLIP baseline70e7ea... also confirms
resident SDXL denoising for all14 cases, so its streamed counterpart can
prove both text and UNet without another duplicate workload.
LTX image-codec baselineb9e7753793d04cadb355602544f9740d passed9/9
actual image-conditioned videos using PNG/RGB, grayscale,RGBA,palette,16bit,
Adam7 and JPEG baseline/progressive/CMYK. This is BEFORE funded decoder
changes; it establishes input compatibility and output artifacts for the
next build. Each result records input byte count and SHA256.
Idle daemon shut down cleanly at23:58:48.513; same build9 now starting with
existing forced-streaming overlay for paired output/session proofs.

Build9 SDXL streamed7474e15bc4194bc7b6c359c599dc4ab6 PASS14/14,
zero tripwires. Independent verify_streaming.py text and denoise checks
both PASS exact decoded-pixel parity against resident70e7ea286a0e4725b98f2f8d8d7411fa.
Both prove peak2 private concurrent stream sessions with correct lane
ownership/lifetime. Cases cover clean/no-CFG, default and explicit
DeepCache branches, long prompts and baked LoRA. SDXL VAE and Anima
streaming pairs remain in progress; these checks do not close universal
streaming, bounded-host GPU-streamed paging or performance gates.

### Complete SDXL host recipe source

Complete source-plus-derived SDXL admission is implemented and independently
source-reviewed, not yet built or runtime-validated. The generic recipe owns
external VAE source/conversion, LoRA masters, selected checkpoint component
slabs/read windows, bake peak, embedded VAE conversion, FP8 and optional shared
UNet block windows. Dynamic quotes retain real warm owners only during an
active snapshot and recompute missing bytes on deferred retries. Admission-only
metadata keys never stand in for physical baked identities. Cold scalar LoRA
controls are funded temporarily and released before full reservation. Metadata
bake/FP8 plans are reused during execution.

LoRA DAGs now begin with the single compound CPU-bake preparation; the redundant
clean-load predecessor is removed. Plain UNet paging is selected from the full
minimum prerequisite-plus-derived peak, so a UNet that fits alone cannot strand
its conditioning/VAE requirements. Existing provider execution remains shared.
Detailed implementation and outstanding proof are in docs/SDXL_HOST_ADMISSION.md.
Prior build9 normal/4GiB/3GiB plain proofs predate this source change. LoRA/FP8
paged transformation support remains unfinished when their full masters cannot
fit; this batch does not claim that separate representation work is complete.

Build9 SDXL VAE streamed07029fcd31e34cea87cfb541c4413adb PASS8/8,
zero tripwires. Paired verifier against7136fcee97554c899dded8927c54c661
PASS exact decoded pixels, matching explicit tiled/untiled decode and
hires encode geometry, peak2 private concurrent sessions. Anima pairs
remain running; no performance or universal-host claim follows from parity.


### 2026-09-18 native lifecycle diagnostic boundary

Read-only kernel journal correlation found paired `refcntRequestReference_IMPL`
state-1/current-0 warnings at 2026-09-17 23:37:37.928627/37.947938,
23:50:40.944169/40.963094, 23:51:48.021585/48.040539,
23:53:33.775219/33.794225, and 23:59:47.575289/47.595809.
Each pair precedes the daemon's `devices:` message by approximately 13–14 ms
from its last warning. The source interval is initial CUDA availability/device
count/property discovery, before NVML probe or NVENC pool initialization.
Installed driver 595.71.05 `common/inc/nvstatuscodes.h` defines status 0x56 as
`NV_ERR_NOT_SUPPORTED`. This identifies the returned status, not the underlying
unsupported driver transition; the warning is not declared harmless.

The single `NV_ERR_INVALID_OBJECT_HANDLE` journal entry at
23:53:12.257620 falls after `scheduler driver: stopped` at 23:53:11.853 and
before `shutdown complete` at 23:53:12.463. No Xid occurred in this inspected
window. Source review found no reset or NVML shutdown race: probe threads join
before graph/deferred retirement and NVENC destruction; NVENC resources close
under their retained primary context before its reference is released. Existing
logs cannot identify the offending native call or even prove that this process
issued it. No driver/configuration change or speculative lifecycle fix follows.

Source-only diagnostic additions in `main.cpp` and `video_encoder.cpp` emit
`[native-teardown]` before/after probe joining, graph retirement, per-device
deferred release, NVENC pool shutdown, native stream settlement, frame release,
encoder release, and primary-context release. Entries carry microsecond wall
clock timestamps for correlation with the kernel journal; primary release also
records its returned CUDA status. Logging exceptions are swallowed so diagnostics
do not change native cleanup failure handling. No extra synchronization, reset,
workload, or restart is introduced. The next already-planned build/restart must
supply attribution evidence; this patch has not yet executed.

Build9 Anima streaming acceptance FAIL despite valid outputs: DiT run
c81066e76df742d5904e026ce30e0f78 returned8/8 with zero tripwires,
but resident/streamed exact pixel differences at0,3,4,6,7 and peak1 private
session. Identical resident repeats also differ (cases1/5 and2/6), so
this is not established as a streaming-only defect. VAE pair streamed
4f473a3f9e59481c82a2bcc419b68e76 returned10/10 valid, zero tripwires,
matching stage/tile geometry, but pixel differences at1,4,5,6,7,8,9
and peak1. Both overlays inherited original anima:1, explaining refusal
and absent overlap. Separate local anima:2 overlays are prepared; original
INI remains unchanged. Bounded INI-controlled stage output fingerprints
will locate first numerical divergence before any tolerance change.
Same build9 is now starting bounded4GiB host + GPU-streaming acceptance.

Build9 bounded host plus GPU streaming8469cd721c27435d87a700ac7765d28b
PASS4/4, zero scoped tripwires,4GiB host domain. verify_host_blocks.py
--bounded-representation streamed PASS exact decoded pixels against
full-host resident2d80c19780aa4a9d8ebe0cac5bd31967 and private session
proof. This constrained-domain run is serialized by its host promises;
peak1 is reported honestly and is not a two-session proof. Daemon stopped
cleanly after active_jobs emptied.
Build10 at12267b62 initially exposed a new header dependency cycle through
ContentKey/model/Gpu. Producer quotes now carry exact payload digest plus
copy lane directly, removing that cycle without changing sharing credit.
The corrected consolidated build is running; all C++ writers remain frozen.
New compare_stage_fingerprints.py compares completed run outputs and
identical repeats, reporting the first exact stage/slot divergence.
Dedicated Anima2 fingerprint overlays are prepared; original INI unchanged.

Build10 completed at3ed2e10a with CUDA dependency guard and no-direct-bus-take
check passing. Final fingerprint signedness warning corrected before link;
SHA stored in /tmp/foxburrow-acceptance-20260917/daemon-build10.sha256.
All C++ writers thawed after binary capture. Daemon starting resident
Anima2 fingerprint overlay on127.0.0.1; diagnostic timings are excluded
from acceptance performance. Next source work: pagedFP8/shared metadata
reuse; remaining native image formats; Anima numerical divergence after
first-differing-stage evidence. No remote modifications.

Build10 Anima fingerprint run956d9e54181c43e289782fc4e8e4f622 completed8/8
with zero scoped tripwires, but every identical repeat differs first at
anima_text_encode slot0 (Qwen hidden). Initial latents and T5 IDs/weights
match. Exact traced query-tile alternatives changed the attention backend
between repeats even when tiled math needed more workspace than fused full
attention. Source correction excludes those memory-dominated alternatives;
true lower-memory fallback remains. This correction is not built/proven yet.
Build10 NVENCpool on5090 now uses1 session instead of4, consistent with
video:1. Boot total-excluded fell4452→2735MiB; usable budget27658→29374MiB.
This is capacity evidence, not a timing pass. Fingerprint daemon stopped
cleanly after active_jobs[]; normal loopback overlay started without
fingerprints for consolidated video performance acceptance.

Build10 video run24d3576244ec44e288f8f3f0c684e93c returned14/14 valid
outputs with zero scoped tripwires. LTX completed in22.401s cold and
9.638/8.489/8.384s thereafter. H3 five-second fresh cases still failed at
37.491s and34.837s (30s gate); DiT compute remained about24s. The slowest
text restore staged24.168GiB with4,442,575 minor faults and15.358 CPU-seconds
across the copy workers, falling to3.81GB/s versus7.91GB/s before the page
faults. Those workers were permanently bound to the GPU NUMA node while the
authoritative masters are deliberately allocated wherever host RAM has room.
The next source batch leaves the bounded workers schedulable while retaining
GPU-local pinned destination buffers. This measured correction is not yet built
or timed.

The first schedulable-reader replay showed that worker affinity was only part of
the defect: after two jobs Linux again invalidated6.38M source mappings, rising
to9.42M during the next restore. Large immutable HostWeightSlabs now receive an
explicit all-active-nodes MPOL_BIND range policy after final population and
before publication. Existing placement is retained (no MOVE flag), every node
remains eligible, and MPOL_F_NUMA_BALANCING is deliberately absent. Non-page-
aligned allocator extents are refused rather than widening the policy onto
unowned allocator metadata. Build and real H3 replay remain pending.

The first9028433a replay correctly refused policy installation on the25.3GiB
master because its jemalloc address had only the historical256-byte contract.
That replay was stopped after two completed jobs and one safely cancelled job;
it is not acceptance evidence. HostWeightSlab now requests OS-page alignment
for allocations at least64MiB while retaining the same declared logical bytes,
allocator/free path and authoritative claim identity. This makes the owned
range directly eligible for mbind without widening across allocator metadata.

The page-aligned081e47a4 replay installed MPOL_BIND on the25.3GiB text and
11.7GiB DiT masters. At the corresponding point the staging counters reported
38 minor faults instead of6.38M. Fresh case2 improved37.397→33.391s but remained
above30s: TE load3.892s, DiT load1.517s, DiT compute24.156s, VAE about2.56s.
The remaining staging serialization was then removed: half-ring waves preserve
one pinned buffer bank for CPU filling while the other bank performs ordered
PCIe DMA. GPU-node worker affinity is restored because the immutable source
policy now prevents automatic migration. Build and full timing proof pending.

Build `99272ef9` completed the real sequential video workload as run
`d041e69ebe034242a6ed0b8e94148680`: 14/14 valid results, zero scoped
tripwires, and no readiness refusals. All H3 stages used the required RTX 5090.
The ten-second H3 cases completed in 57.6--63.4 seconds and passed the
100-second gate. LTX completed all four cases. The five-second H3 gate remains
open: the cached case completed in 28.3 seconds, while fresh cases completed in
32.27 and 33.68 seconds. The immutable-master policy reduced the observed
110.66GiB staging pass to 34 minor faults and no major faults; the remaining
fresh-case excess is in the video VAE's unconditional 256-pixel spatial tile
grid (2.6--3.9 seconds in these geometries).

Commit `2571d456` removes that hidden fixed spatial choice. H3 video decode now
publishes separately traced untiled and 256-pixel blended alternatives, and
execution consumes the exact committed tile geometry. Temporal chunking is
unchanged. This source checkpoint is pushed but not yet built or exercised.

The same acceptance review localized the remaining SDXL throughput regression
to removed denoise fusion. Current staged execution launches a separate CFG
batch-2 UNet forward for each request. In the measured four-job 40-step cohort,
the overlapping base and hires denoise unions alone total 5.20 seconds per
image before VAE and scheduling overhead. The former batching INI fields have
no active fusion consumer. Restoration must batch compatible ready denoise
stages while retaining per-attempt claims, per-request random streams,
cancellation fencing, resource accounting and one latent publication per
original stage.

Commit `6311fb13` replaces copied request-image byte vectors with immutable
shared `EncodedImageBytes` ownership. HTTP moves the Beast `string_body`
allocation into the request owner, and WebSocket binary handling moves the
completed `flat_buffer` allocation rather than materializing a string and then
a vector. Atomic tagger, upscaler and background-removal preparation release
their encoded source after publishing the prepared tensors. Generate-family
requests share the same owner across copied parameter snapshots. This source
checkpoint is pushed but not yet built or exercised. Binding those transport
allocations to authoritative host accounting and releasing generation inputs
after all preparation consumers publish remain open.

Commit `f7f3b81f` closes that source-level ownership gap. Job admission adopts
the actual HTTP string capacity, WebSocket flat-buffer capacity, or native
vector capacity into the shared physical host ledger without copying it or
inventing pending credit. The ledger claim and receive allocation retire
together after every declared encoded-input consumer completes. The declared
barrier covers ordinary preparation stages and SDXL's direct enhance-source
decode; a DAG with no declared consumer retains its bytes until terminal rather
than releasing speculatively. Build and real-workload proof remain pending.


### Anima repeat divergence localized to Qwen attention selection (source fix pending validation)

Build10 resident run `956d9e54181c43e289782fc4e8e4f622` completed all eight
requests with valid outputs and no allocation tripwires. Exact stage hashes
localize the first difference in every repeated pair to text-encode slot 0
(Qwen hidden states). Initial latents, T5 IDs and prompt weights are identical.
The selected Qwen query tiles changed for pairs 0/4, 1/5, 2/6 and 3/7:
respectively 0/3, 0/4, 0/5 and 6/1. Query slicing selects explicit FP32 math
attention instead of the full fused backend and changes reduction order.
These small-prompt tiled plans used more workspace than the full alternative;
learned timing noise was selecting a different numerical path without any
memory benefit.

`image_family_resource_plan.cpp` now keeps a query-tiled alternative only
when its exact traced workspace is smaller than the untiled trace. Retained
weights, streaming rings, output ownership and load scratch are identical
at each compared residency depth. Actual memory-saving fallback plans remain
available. This change has not yet been rebuilt or exercised. Repeat and
resident/streamed acceptance still require exact output comparisons; no
comparison tolerance was changed. Genuine low-memory math fallback needs
separate numerical validation because different reduction order does not
promise bitwise identity with fused attention.
## September 18 core performance acceptance

Revision `cf5d2a6b` met the current production-shaped timing gates through
the real WebSocket API. The matched Sucrose Nova SDXL fixture returned 12/12
valid images with zero tripwires and 3.694 seconds/image aggregate across four
RTX 5090 lanes (`fd09a94dfa82478984fa4ff5dfc5c6e7`). The production NVFP4 H3
five-second fixture returned 4/4 valid videos at 26.054, 29.496 and 29.504
seconds for the three measured jobs (`5ade3fab5cb141b09f160c3abb6ddb69`).
Every H3 stage stayed off the RTX 5080; the log proves text retirement before
DiT admission and no streaming for these videos.

The preceding complete video run returned 14/14 valid outputs with zero
tripwires (`7d95eb513af34e7e9212c9d0a9f8a05c`). Its ten-second H3 jobs completed
in roughly 55--59 seconds, and measured LTX jobs completed in
8.797--9.928 seconds. The legacy local INT8 H3 encoder missed the five-second
limit by about 1.5 seconds; production uses the explicitly tested NVFP4 encoder.
The remaining first-use DiT metadata delay was removed from the critical path
by building the exact immutable plan concurrently with text execution. A
following mixed workload exposed that the background trace lacked a current
CUDA context for Sage capability queries. The timing result is retained for
comparison but is not clean release evidence until the guarded rebuild passes.
