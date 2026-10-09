# Foxburrow requirements and working rules

Authority: owner instructions, consolidated 2026-09-13. These requirements
supersede conflicting historical plans, memory notes, implementation choices,
and accepted-risk statements. They describe obligations, not a claim that the
current implementation satisfies them. Changes require an owner directive.

Foxburrow must turn a changing queue of inference jobs into correct results as
quickly and efficiently as the available hardware permits. It owns execution
within a host: stages, GPU placement, model loading, RAM and VRAM management,
transfers, concurrency, and recovery. The bot coordinates demand and placement
across hosts.

**Governing law: work never OOMs; work always fits; work can always be admitted.**

## Execution and resource requirements

1. **Every job is decomposed into stages.** Preparation, text encoding,
   denoising, VAE operations, upscaling, and other work expose dependencies,
   required components, inputs, outputs, and resource needs. No opaque job
   execution path may bypass scheduling or memory management.

2. **Every GPU stage is independently placeable on any capable, permitted GPU.**
   A job does not belong permanently to its first card. Every successive stage
   can move to the best card for that stage. Earlier placement must not impose
   unnecessary affinity on later work. Explicit prohibitions remain binding.

3. **Move intermediates to the weights when that avoids expensive model
   transfers.** Prioritize GPUs holding the exact components needed. Moving
   latents between GPUs is cheap relative to uploading model weights from host
   RAM. A host-cache hit still incurs H2D and is not a GPU-residency hit. Price
   transfers using the actual links and transport available.

4. **Optimize completion time and useful throughput together.** Placement
   considers computation, missing weights, intermediate transfers, eviction
   consequences, competing work, and queue urgency. Concentrating same-model
   work can save uploads; spreading it can finish sooner and occupy idle cards.
   Choose from current demand and measured costs, not a blind fixed preference.

5. **Streaming is universally supported and avoided whenever possible.**
   Components use shared streaming infrastructure rather than private engine
   memory managers. Prefer resident execution when the working set can
   reasonably be made resident. Account for repeated block uploads across
   every forward or denoising step. A smaller footprint does not make streaming
   inexpensive.

6. **Tiling is supported and avoided whenever possible.** Compare tiled
   execution against making room for untiled execution. Include the models
   that would be evicted, their likely reuse and reload cost, exact job
   geometry, and running and waiting work. Neither always tiling under pressure
   nor always evicting for untiled execution satisfies this requirement.

7. **Decisions use the exact execution state when they take effect.** Placement,
   eviction, streaming, and tiling reflect this exact job and this exact card
   at that exact moment: ownership, residency, available capacity, and
   concurrent commitments. Do not freeze choices from startup assumptions,
   card-class tables, or stale admission snapshots. Coordinate checking and
   committing so another lane cannot spend the same capacity in between.
   Revalidate when the premises change.

8. **Know what a stage actually needs before executing it.** Compute weight
   bytes from the actual representation, including quantization and LoRA
   changes. Compute geometry-dependent storage from the request. Measure
   variable library workspace and retain useful learning. Distinguish shared
   components from additional copies and account for overlapping stages.
   Arbitrary per-family memory constants are not knowledge.

9. **One authoritative system accounts for memory and controls its use.**
   Models, intermediates, workspaces, streaming buffers, pending frees, and
   captured-graph storage have explicit ownership and lifetimes. Scheduler,
   allocator, loaders, and eviction consume the same truth. No hidden engine
   allocations or independent capacity models may disagree about the same
   bytes. Runtime policy uses internal accounting; NVML and cudaMemGetInfo
   serve telemetry and boot measurement, not runtime admission or eviction.

10. **Capacity adapts across arbitrary workload changes.** Redistribute memory
    at runtime as the working set changes. No fixed partition or unused
    component reservation may strand usable capacity. Free bytes that cannot
    satisfy the next supported stage are a problem to resolve, not an adequate
    explanation for refusal. The arena must be able to recarve at runtime.

11. **Residency saves work; it never prevents work.** Keep useful models hot.
    Price eviction using restoration cost and anticipated demand, choosing the
    least costly sufficient set rather than indiscriminately emptying a card.
    These preferences yield when execution needs space. Idle cached objects
    cannot keep a capable GPU unproductive. Lifetime protection for active
    computation is distinct from retention preference.

12. **Accepted work progresses without hidden capacity waits.** No allocation
    loops sleeping for another lane to release memory, endless refusal or
    reassignment cycles, or repeated recovery without progress. Arrange the
    required space and execute. Escalation must be bounded and effective, up
    to destructive card recovery when necessary. Routine work must not depend
    on repeatedly reaching that last resort.

13. **Concurrency increases useful work safely.** Multiple cards and multiple
    stages on one card operate together without corruption or host-wide
    serialization. Common allocation and free paths must be inexpensive.
    Shared locks, driver operations, and whole-device synchronization must not
    queue independent work behind one slow operation. Synchronize the actual
    dependency. Concurrent stages must not double-spend capacity or invalidate
    one another's weights, intermediates, workspaces, or stream ownership.

14. **Ownership survives asynchronous execution, cancellation, and retries.**
    Producer completion does not release an output still needed by a consumer.
    Tensor-handle destruction does not prove GPU completion. Transfers,
    kernels, shared weights, LoRA mutations, and graph replay must finish
    using storage before it is repurposed. Old attempts cannot modify a
    replacement job. Recovery must preserve these guarantees.

15. **Reuse depends on exact contents and representation.** Share compatible
    host masters and device copies across checkpoint names and jobs. Different
    weights, LoRA ordering or scales, precision, and file versions cannot
    receive false sharing credit. Concurrent requests for the same missing
    model share preparation instead of duplicating reads, baking, allocations,
    and uploads.

16. **Host memory and data movement belong to the same performance problem.**
    Avoid disk rereads, unnecessary host copies, duplicated per-GPU master
    caches, and RAM-pressure cycles that destroy useful GPU residency. Overlap
    transfers and computation where safe and useful, accounting for contention.
    Adding GPUs must not multiply preparation work or overwhelm shared storage
    and links.

17. **The bot anticipates demand; the burrow executes intelligently.** The bot
    directs host-cache preparation using history and live demand. Cold disk
    loading must not occupy a GPU execution lane. Video preference preserves
    video service while allowing image work to use otherwise idle capacity.
    Warm-model preference cannot starve cold models or disregard service
    urgency. Host preparation does not authorize speculative VRAM prewarming.

18. **Execution preserves the requested result.** Memory pressure cannot
    silently change the requested model, precision, geometry, or other
    semantics. Streaming and tiling implement their operations correctly.
    Corruption, NaNs, missing work, or an eventual successful retry following
    an internal correctness failure remain defects.

19. **Telemetry explains actual cost.** Distinguish preparation, loading, H2D,
    intermediate transfers, allocator waiting, synchronization, and
    computation. Text-encode time must not secretly include model loading.
    Report real component residency, placements, evictions, and transfer
    bytes. Measure useful GPU work and completed jobs, not just occupied VRAM
    or busy lane counters.

20. **Prove the system under its real workload.** Validate through the
    production protocol with concurrent lanes, multiple cards, alternating
    models and families, LoRA variants, resident/streamed and tiled/untiled
    choices, cancellation, recovery, and sustained pressure. Correctness,
    latency, throughput, and unnecessary H2D all matter. An isolated allocator
    test or source audit establishes only its limited result.

## Additional explicit rules

21. **Parallel stages on a single GPU are required.** Cards such as the RTX
    5090 can execute several stages concurrently. Support this safely, with
    accurate combined resource accounting, shared-component lifetime
    protection, and correct stream synchronization. One-stage-per-card is not
    an acceptable universal simplification.

22. **GPU restrictions and preferences are first-class policy.** Some GPUs are
    forbidden or preferred for particular stage types, engines, and models.
    Enforce prohibitions at actual stage placement, including retries,
    recovery, batching, and every alternate dispatch path. Apply preferences
    when choosing among eligible GPUs. Distinguish a preference from a ban;
    mobility does not override either hardware capability or explicit policy.
    Settings use INI configuration or the API/WebSocket interface, never
    environment variables.

23. **Project-only attribution everywhere.** Repository content, source
    comments, documentation, commit messages, trailers, pull requests, issues,
    and other project artifacts must contain no authoring-tool, assistant,
    model, or provider attribution, self-reference, generated-by notices, or
    provenance claims about how the code was written or worked on.

24. **Commit and push often, including incomplete work.** Compilation is not a
    prerequisite to preserving progress. Clearly record incomplete work and
    validation status. Work in the normal shared checkout on the existing
    primary branch; avoid extra branches, worktrees, or unusual workspaces.
    Preserve enough current context in the GitHub repository for any successor
    to resume immediately. Local-only notes are not an adequate handoff.

25. **All settings are controlled through INI or API/WebSocket.** No
    environment-variable settings, tunables, diagnostic switches, temporary
    overrides, or hidden policy inputs. This applies during development,
    testing, troubleshooting, and production. Expose settings through the
    appropriate INI or API/WS interface.

26. **Replace obsolete code completely.** Redesign and rewrite whatever the
    investigation requires. Remove superseded implementations and compatibility
    paths rather than keeping the old system alongside its replacement.

27. **Remote machines are read-only unless specifically authorized.** Reading
    server state, burrow logs, and the production database is authorized.
    Restarting the local test bot and local burrow is authorized. No remote
    modifications or restarts without specific owner permission.

28. **Implement the sweeping redesign before testing.** All workload execution
    and validation run on the development host. The owner explicitly requires
    huge, coherent change batches and approximately 98% implementation before
    testing again. Do not alternate small patches with test runs. Finish the
    replacement mechanisms and remove the superseded paths first, then build
    and validate through the real daemon workload. Inspect existing
    production-shaped test tools before using them. Remote observation remains
    read-only. Report actual completeness and evidence; do not invent a
    percentage.


29. **Real daemon workloads determine acceptance.** Start the actual burrow
    and drive production-shaped jobs through its real API using real models
    and GPUs. A Python client is a workload driver, not a simulated execution
    engine. Isolated checks establish only their narrowly stated findings;
    they cannot stand in for successful real workloads. Prioritize fixing the
    failures observed under that workload.

30. **Production CPUs are slower than the development host.** Performance is
    a primary concern throughout the redesign. Share and reuse expensive
    preparation, keep scheduling and allocation paths inexpensive, and account
    for CPU work and synchronization when evaluating throughput and latency.
    Local CPU speed must not conceal production bottlenecks.

31. **Production uses the tagger, not captioning or VLM inference.** Do not
    spend redesign or validation effort on the unused captioning/VLM system.
    Tagger correctness, preparation, placement and performance remain in scope.
    Shared infrastructure work must serve the production workloads.

32. **Immediate restoration scope is tagger, upscaler, background removal,
    SDXL, Anima, H3 and LTX.** On September 14 the owner directed a working
    local burrow within the next one to two hours. Prioritize completing,
    building and proving those paths through the real daemon. Other families
    can follow later. Preserve the full requirements and report any remaining
release work honestly; a runnable process alone is not passing workload
evidence.

33. **Video admission is exclusive per physical GPU.** Every video family has
    a whole-job concurrency limit of one on a card. Two H3 jobs may never
    overlap on one card, and video and SDXL work may never overlap on one card.
    This limit spans all stages and the gaps between them; transient stage
    claims cannot stand in for the job-level admission commitment. Configure
    the limit explicitly as `video:1` in INI and enforce it at dispatch.

34. **H3 placement and component order are strict.** The RTX 5080 may never
    execute any H3 stage. H3 loads and executes its text encoder, completely
    unloads the text encoder, and only then loads the DiT. H3 videos up to five
    seconds must execute fully resident without weight streaming.

35. **Minimum production performance is an acceptance requirement.** A
    five-second H3 video may complete in approximately 42 seconds (owner
    acceptance revised September 18), and a ten-second H3
    video in approximately 100 seconds, never slower under the acceptance
    workload. LTX work on the RTX 5090 should complete in approximately 18
    seconds. The RTX 5090 must sustain three to four parallel SDXL jobs,
    including massive images, with approximately two to five seconds per
    image. Validate these targets through the real protocol and record exact
    geometry, model, concurrency, placement, and timings with the result.

36. **Do not delegate project work to sub-agents.** Implementation,
    investigation, review, testing and documentation are performed directly in
    the primary checkout. Historical authorization or requests for parallel
    agents no longer apply.

37. **Glucose production slots (September 18).** The 5080 serves SDXL (including hires), upscaling and LTX. The 5090 permits three parallel SDXL jobs, one Anima job, and one
    shared H3/LTX video slot. These are shared card limits, not independent
    capacity pools: SDXL, Anima and video are mutually exclusive on the 5090.
    Configure image_families:1 alongside video:1; SDXL jobs may overlap only
    with other SDXL jobs, up to the configured limit of three.
    Idle capabilities must not disappear merely because fleet demand hints
    mention another family. Advertised free capacity must respect these limits.

38. **H3 must match Sucrose exactly (September 18).** Use Sucrose's H3
    settings and model files, including text encoder, DiT, video/audio VAEs,
    tokenizer and auxiliary model data. Verify file contents, not filenames.
    Do not substitute another precision or encoder while diagnosing corruption.
    The production bot's per-job settings are part of the effective configuration.

39. **Automatically rebuild GPUs that cannot recover (September 18).** Detect
    persistent driver/library execution failures and context corruption, stop
    scheduling work onto the affected GPU, and escalate bounded recovery to
    teardown and reconstruction. Do not leave a failed GPU permanently offline
    awaiting manual intervention or consume every job's retry budget on it.
    Context recreation must preserve ownership safety; never reset a context
    while its old library handles, tensors or work may still be used.
    The owner explicitly accepts restarting the whole burrow through systemd,
    including temporary interruption of healthy GPUs, to recreate GPU state.

40. **The tagger is its own entity (October 8).** In the owner's words: "The
    tagger is its own separate entity. Its weights and workspace are loaded on
    startup for every card marked tagging." "The tagger does not take a lane.
    It is its own lane in addition to any and all other lanes. It comes first,
    it is never stopped except in the one extremely rare situation where I
    allowed you to stop it only when training needs the memory." "In all
    other cases every other job fails to allow the tagger to run."
    - A card is marked tagging by pinning a tagger in its GPU section
      (`pinned = JTP-3`). A card that merely permits the tag op does not tag.
    - Tagging is a queue: a tagger that is busy is still a tagger, and a tag
      job on it waits its turn. A burrow says at once when it cannot tag (the
      training exception), so that the bot never chooses it then.
    - "Whatever you implement, you must not break the existing allocator or
      scheduler. It must still be aware of the memory being used by the
      tagger, and it must be aware that it can never have it." The tagger's
      memory is therefore a standing reservation in the allocator's own
      ledger, counted by every admission and every fit test, never a side
      account.
    - The one exception is a training job that "absolutely has to have" the
      memory: one with no plan that fits its card beside the tagger.
    - Each burrow reports, per tagger, how many tag jobs are on it and what
      else is running on its card; the bot chooses the least loaded tagger,
      keeps one second a burrow and five seconds in all, and treats a tagging
      failure as "no verdict", never as an error.
    - Never a temporary fix for any of this: "We will not ship shit temporary
      fixes."
    Tag jobs were ordinary lane stages from September 13 to October 8, which
    is what this replaces; do not route them through the staged scheduler's
    lanes again.

## Continuity

Read this file before changing execution, scheduling, caching, memory,
transfers, or recovery. Preserve these requirements when changing mechanisms.
Historical documents describe intent or past behavior; inspect source to
establish present behavior. Do not silently promote an old implementation
choice into a requirement or use it to relax an owner instruction.
