# One plan system for every family (design, 2026-12-16, second version)

**Status: DESIGN ONLY. Nothing here is built. No code is written until the owner signs off.**

Owner's orders, 2026-12-16:
- "Re-assess the entire plan system as it exists now across all families."
- "The entire plan system should become a single unified class or set of classes, abstracted enough that it
  can be used for all families we support."
- "Plan big, run small > I don't like this, don't do this. The whole point is to minimize H2Ds by allowing to
  keep small weights on cards, and jobs have to fit in tight constraints on limited, cheap consumer GPUs."
- "Always build the BEST version, regardless of your personal cost or development cost."
- "It doesn't have to be EXACT exact just like, within a few dozen mb."
- "YOU should determine the bucket sizes during the design phase of each family, don't make it runtime
  dynamic." (Superseded for sizes: this version has no buckets at all. Kept as a rule: nothing in this
  design is tuned at run time.)
- "We're still discussing, don't start working until I've signed off on the design!!"

This design replaces section 1 of plan-builds-loader-2026-12-16.md.

## What the plan system is for
For one stage on one card, a plan lists the ways the stage can run (weights resident, streamed, tiled) and
what each costs: durable bytes, workspace bytes, H2D bytes, compute. The scheduler picks a card and a way from
those numbers, and the stage then runs exactly the way that was picked. Today each answer costs a full trace
of the model, 0.3-6 s, for nearly every job, on the placement path. This design makes the answer cost
microseconds to a few milliseconds, with the bytes within the owner's tolerance and never under.

## 0. Duplication search (the design includes searching every bit of code for duplication and correcting it)

Every resource-plan site in src/ was read on 2026-12-16
(`grep -n "shared_resource_plans(\|cached_resource_plans(\|shared_model_plans("`).

**Two caches doing one job.**
- The burrow-wide `ResourcePlanCache` (`shared_resource_plans`, `shared_model_plans`) has 10 sites:
  - sdxl_resource_plan.cpp:787 (denoise template), stage_decomposers.cpp:1245 (VAE template);
  - h3_resource_plan.cpp:340, ltx_resource_plan.cpp:387;
  - image_family_resource_plan.cpp:279 and :350 (Anima/MOSS, only when the job exists);
  - bgremover, embedder, text_embedder, tagger, upscaler.
- The per-attempt `Stage::resource_cache_` (`cached_resource_plans`), thrown away with the attempt, has 19 sites:
  - stage_decomposers.cpp:828 (SDXL CLIP), :952 (the SDXL denoise wrapper around the shared template),
    :1213 (the SDXL VAE path not shared);
  - image_family_resource_plan.cpp:350 (Anima/MOSS with no job);
  - all 12 training sites (train_stages.cpp:2199, 2291, 3145, 3378, 3800, 4045, 4279, 4369, 4613, 4867, 5065, 5260).

**About eight key builders, each written by hand in its own style.**
- Styles: ostringstream (H3, LTX, image family), `DenoiseTemplateKey` (SDXL denoise), string concatenation
  (SDXL CLIP/VAE, training, upscaler), `ContentDigest` (`generate_plan_signature`), `shared_model_plans`' own
  suffix.
- Each one repeats the card, workspace grant, cuDNN determinism and TF32, prefetch depth and stream settings
  by hand.

**Two tracers doing one job.**
- `MetaAllocationTraceScope` (lora.cpp:55): runs the real model code on meta tensors and counts allocations at
  the Meta allocator. 17 files use it.
- `ResourceLiveness` (resource_liveness.hpp): shape arithmetic written by hand beside the model code. 7 files
  use it (SDXL denoise, qwen3, Sage, MOSS, tagger, text embedder, image family).
- Both carry their own copy of the live/peak count and the best-fit graph-pool simulation
  (lora.cpp:87-100 and resource_liveness.hpp:54-60).

**Three post-lookup "attach the owners" copies.**
- `shared_model_plans` (prepared models, retained components);
- diffusion_text_resource_plans (LoRA factors);
- the image family's host-owner attachment.

**One ad-hoc plan path outside any cache scheme:** `prewarm_h3_dit_resource_plan` (std::async in
H3TextEncodeStage::run).

All of the above become the classes in section 4. No other plan path survives.

## 1. What the keys contain today, and what it costs

### What wrongly enters the keys

| Site | Wrongly in the key | What the plan actually reads |
|---|---|---|
| SDXL denoise (sdxl_denoise_template_key) | prompt text, negative prompt, CFG value, denoise strength, hires settings, steps | latent shape, encoded text shapes, UNet layout, sampler class, forward count |
| LTX, every op (ltx_resource_plans) | `generate_plan_signature` (model name, steps, CFG, sampler…), LoRA contents, every bundle source | that op's inputs and weights layout |
| Anima/MOSS, every op (:279/:350) | `generate_plan_signature` | the same |
| Every family | steps (they set only `forward_count`: ltx:279, h3:595, sdxl:183/231, image:182) | — |
| Every family | the card's index or UUID | the card model and workspace grant |

### Measured cost

Sucrose, old binary, last ~12 h of its log, 2026-12-16:

| Op | Builds | Total build time |
|---|---|---|
| SDXL denoise_base | 101,576 | 9,133 s |
| H3 templates | 96,012 | 18,866 s |
| LTX VAE decode | 1,329 × 5.8 s | 7,718 s |
| H3 VAE decode | 10,187 × 756 ms | 7,704 s |
| LTX DiT | 12,334 × 296 ms | 3,657 s |

Glucose's earlier runs: MOSS VAE decode built 3,503 times (2,329 s).

**Where the LTX VAE decode's seconds go** (Glucose log, `[ltx-vae-plan]` timestamps, 2026-12-15): the builder
traces every tile of every tiling candidate. A candidate with no tiles or large tiles takes 40-130 ms; a
candidate with 1-latent tiles takes 2.3-3.7 s. The time follows the number of operators traced. Every tile
repeats the same convolution shapes, so this is trace time, not cuDNN setup.

### Prod traffic

Last 150k queue rows, finished jobs, read 2026-12-16.
- **Steps:** TXT2IMG has 31 distinct values (20/30/50/40 are 93%). Hires is always 15. Video is always 8.
- **Image sizes:** SDXL-class 211 distinct, MOSS 84, Anima 19. 1024×1024 and 640×768 are 60% of TXT2IMG.
- **Video:** H3 115 distinct sizes, LTX 115. Frames are 121/241/361/481 for over 99%.
- **H3 text tokens:** continuous, about 280-760 by a chars/4 estimate. Exact-key caching cannot work for the
  H3 DiT: sizes × frames × tokens never repeat often enough.

## 2. Research (2026-12-16)

### What the field does
- **Buckets** (vLLM, SGLang diffusion, NVIDIA's CUDA Graph guidance) and **planning at an upper bound**
  (Nimble, TensorRT profiles, ExecuTorch) both reserve more than the job needs. The owner rejected this:
  over-reserving pushes resident weights off tight cards.
- **Symbolic shapes** are the state of the art. The model is traced once with sizes as symbols; every
  allocation's size is a formula; shape-dependent branches are recorded as guards; a new shape is evaluated,
  not traced. PyTorch's `ShapeEnv` (torch.compile dynamic shapes), TVM Relax (2023), SoD2 (ASPLOS 2024, covers
  Stable Diffusion) and BladeDISC++ (2024, per-op memory as symbolic expressions) all work this way.

### Probe 1: LibTorch's own symbolic sizes do NOT work in C++ (measured)
The earlier version of this design proposed implementing `c10::SymNodeImpl` in C++ and letting LibTorch's
operators carry our expressions. I tested that on our pinned LibTorch 2.13 with a throwaway program
(scratchpad, not in the repo): a C++ `SymNodeImpl`, symbolic-sized meta tensors, 84 operator calls.

**10 passed, 74 failed.** Passing: clone, contiguous, transpose, unsqueeze, squeeze, select, zeros_like,
masked_fill, arange, sym_size. Failing, among others: add, mul, silu, linear, matmul, reshape, flatten, cat,
chunk, softmax, sum, mean, conv2d, pad, interpolate, embedding, and `size()` itself. The errors are
"TensorIterator does not support symbolic shapes; please implement this operator in torch/_refs", "SymIntArrayRef
expected to contain only concrete integers" and "PyTorch was compiled without Python support".

LibTorch's C++ kernels hand symbolic shapes to Python. Without Python, the c10 route means writing our own
kernel for nearly every operator AND depending on c10's unstable symbolic internals (strides and contiguity
become symbolic too). **That route is dropped.** The owner's other option stands: the symbolic layer is
ours, maintained entirely in the engine, with ideas taken from PyTorch's Python side.

### Probe 2: LibTorch's C++ operator observer works (measured)
`at::RecordFunction` thread-local callbacks (the profiler's hook, a supported C++ API) report every operator
the dispatcher runs on meta tensors, nested ones included, with inputs and outputs:
`linear` → `view`, `t`, `transpose`, `as_strided`, `addmm`, `view`. This is the hook the design uses. It only
observes; LibTorch's kernels keep computing every result.

### Risk found in our code
Execution requires each operator's plan to match its exact geometry (convolution_plan.cpp:844,
attention_plan.cpp:533/:569, nvfp4_native.cpp:229). Commit 85ad69c6 (H3 128 / LTX 1,024 token buckets) traces
at the bucket's size, so its operator plans would not match a real job. It was never built or deployed. Its
bucket logic is removed by this design; its `h3_build_pack` de-duplication stays.

## 3. The idea in one page

**Trace once per code path, with every size carrying its formula. Evaluate per job.**

1. **The trace stays a real, concrete trace.** The model code runs on ordinary meta tensors at the job's
   real shape, exactly as today. LibTorch's kernels, our managed operators and the Meta allocator all work
   unchanged. Nothing depends on c10's symbolic layer.
2. **A shadow shape rides along.** Beside each traced tensor we keep its shape as expressions in the job's
   symbols (`W`, `H`, `F` frames, `T` text tokens, `S` steps, `B` batch). The operator observer applies one
   small **shape rule** per operator to carry the expressions from inputs to outputs.
3. **Every allocation gets a formula.** When the Meta allocator sees an allocation, the trace pairs it with
   the output tensor it belongs to and records `bytes = align(numel(shape) × item size)` as an expression.
   The result is a **template**: the ordered list of allocations (formula sizes) and frees, the operator
   geometries (formulas), the plan's scalar fields (formulas), and the **guards**.
4. **Guards record every shape-dependent decision.** When model code compares a size, loops on it, or turns
   it into a plain number, the trace records the condition. A template applies to a job only if all its
   guards hold for that job's numbers. Otherwise that job is traced, and its trace becomes another template.
5. **Per job:** bind the symbols, check the guards, evaluate the formulas, replay the same live-bytes and
   graph-pool simulation used today on the evaluated sizes, look up operator plans for the evaluated
   geometries. No model code runs.

**There are no buckets.** Every job gets its own numbers. Steps are just a symbol.

### Why this cannot go silently wrong
The trace is concrete, so every formula is checked against a real number at the moment it is made, and a
template must prove itself at other shapes before it is trusted:

- **R1. Every operator's rule is checked on every trace.** The rule's output shape, evaluated at the trace's
  numbers, must equal the real output shape LibTorch produced. A mismatch is an error: no template is made.
- **R2. Every allocation must be explained.** Each allocation the Meta allocator sees must pair with a
  formula that evaluates to exactly its bytes. An unexplained allocation means no template is made.
- **R3. A template is never used along a dimension it has not been verified along.** The first time a job
  brings a new value for a symbol (the first other width, the first other token count…), the job is ALSO
  traced in full, before the template's answer is used, and the two are compared. After a symbol has varied
  and passed, checks are deferred and periodic (every 64th use, through the existing DeferredPlanChecks).
- **R4. The comparison is one-sided.** The template's answer must never be under the full trace, and at most
  **32 MiB** over, for every byte field of every alternative; the event counts must be equal.
- **R5. Any failure is loud and safe.** The template is discarded, an error names the first differing event
  and its operator, and that key is served by exact traces from then on (section 4.6).

Model code that has not been converted to carry formulas is therefore safe. It either produces a guard that
pins the template to one size, or fails R3 the first time a size differs and falls back to exact traces. It
can never produce a wrong plan that is used. Converting model code is what buys reuse, never what buys
correctness.

## 4. The classes

### 4.1 `SizeExpr`: the expression engine (ours)
- Integer expressions over named symbols: constants, `+ − ×`, floor and ceiling division, modulo, min, max,
  align-up. Real-valued polynomials for the cost fields (compute_operations).
- Hash-consed, so equal sub-expressions are one node and an evaluation computes each once.
- Light normalisation only (constant folding, sorted sums and products), for compactness and to recognise
  equal guards. **Correctness never depends on simplification:** evaluation is a checked int64 tree walk.
- Relations (`==`, `!=`, `<`, `<=`) for guards.
- Ideas taken from PyTorch's `ShapeEnv` and its sympy functions (FloorDiv, CeilDiv, Mod, Min/Max): symbols
  with a current value, guards recorded at the point of decision. We do not port sympy or ShapeEnv's solver.

### 4.2 `Dim` and the size accessors: how model code carries formulas
- `Dim` is a size: its value, and its `SizeExpr` (null outside a trace or when constant). Arithmetic on `Dim`
  builds expressions; outside a trace it is plain integer arithmetic.
- `fb::dim(tensor, i)`, `fb::shape(tensor)`, `fb::numel(tensor)` return `Dim`s from the shadow shape.
- Shape-taking operators get thin wrappers that take `Dim`s and pass the formulas to the trace:
  `fb::view`, `fb::reshape`, `fb::expand`, `fb::empty`, `fb::zeros`, `fb::arange`, `fb::narrow`, `fb::slice`,
  `fb::pad`, `fb::interpolate`, `fb::repeat`.
- Comparing two `Dim`s returns a plain `bool` from the values and records a guard. Converting a `Dim` to
  `int64_t` records an equality guard (the template is pinned to that value).
- **Repeat regions** for loops whose bodies repeat: `fb::plan_repeat(count, body)` traces the body once per
  distinct tile shape and records "repeat `count` times" with `count` a formula. Tiled VAE decode and the
  upscaler use it for interior, edge and corner tiles. Without it a tile loop's count becomes a guard and the
  template is pinned to one size. R3 and R4 check repeat regions like everything else.

### 4.3 `PlanTrace`: the one tracer (replaces both tracers)
- One scope that owns: the Meta allocator hook (from MetaAllocationTraceScope), the operator observer, the
  shadow-shape table, the event list, the guards, and the live/peak/graph-pool simulation (one copy).
- **Shape rules:** one small function per operator the engine reaches: elementwise and broadcasting,
  reductions, matmul/addmm/bmm, cat/stack/split/narrow/slice/select, view family, permute/transpose,
  pad, interpolate, pooling, pixel shuffle, embedding, factories, copies and casts. About 70 distinct LibTorch
  functions appear in our sources; their nested leaf operators bring the rule set to roughly 100-150.
  - A rule for a composite operator covers its nested operators.
  - An operator with no rule and no ruled nested operators is an error (no template; exact tier).
  - An operator given plain integers where a formula was needed treats them as constants. Where the shapes
    then require an equality (numel conservation in a view), the rule records it as a guard.
- **Our managed operators** (convolution, attention, Sage, NVFP4, fused kernels) already compute their own
  meta results. They are converted to `Dim` directly and record their geometry as formulas.
- `ResourceLiveness`' hand-written plans (SDXL denoise and the others) move onto `Dim` and the same event
  list. Its separate simulation copy is deleted.

### 4.4 `PlanTemplate`
- The events (allocation with a formula, free), repeat regions, operator uses (kind, geometry formulas),
  scalar fields as formulas (forward count, H2D per forward, compute operations, tile sizes), the guards, and
  which symbols have been verified (R3).
- `evaluate(bindings)` returns the same `StageResourcePlan` alternatives a full trace returns.
- Operator plans (cuDNN, attention backend, cuBLASLt, Sage) are not formulas. The evaluated geometry is
  prepared through the existing per-geometry caches (`prepare_convolution` and the rest), once per new exact
  geometry, and saved to disk (4.7). Their workspace bytes enter the plan as today.

### 4.5 `PlanKey`: a key built only from typed fields
- **Added by PlanKey itself:** the family and op; the card's MODEL (not its index or UUID, so identical cards
  share); the workspace grant; cuDNN determinism and TF32, cuBLAS TF32; the weights' LAYOUT hash (names,
  shapes, dtypes), never contents, labels or LoRA bytes.
- **Added by the family, through typed setters only** (`flag`, `choice`, `count`, `layout`): the settings that
  change which code runs.
- **Sizes are not in the key.** They are the bindings. There is no free-text setter, so prompt text and job
  settings cannot enter. `generate_plan_signature` is deleted.

### 4.6 `PlanCache`: one burrow-wide cache with two tiers (replaces both caches)
- **Template tier:** key → its templates. A job takes the first template whose guards hold.
  - At most 16 templates per key. Past that, an error is logged and the key is served by the exact tier.
- **Exact tier:** key + bindings → the plans of a full concrete trace. This is today's behaviour with correct
  keys. It serves:
  - families not yet converted (training starts here: its sizes are the trainer's fixed aspect buckets and
    repeat exactly between segments);
  - any key whose template failed R1-R5 or passed the template limit.
- A small in-memory memo of evaluated plans (key + bindings) skips even the evaluation for repeats.
- Holds the R3 verification and the deferred periodic checks (DeferredPlanChecks, already written).
- `Stage::resource_cache_` and `cached_resource_plans` are deleted.

### 4.7 Kept on disk
- <cache dir>/plan_cache: the templates, the exact-tier plans that have been reused at least once, and the
  operator plans' results per card model and geometry (workspace bytes, chosen engine, cuDNN's serialized
  plan, which ConvolutionPlan already keeps).
- Every file carries ONE build hash over the burrow binary, every mapped library and the CUDA, cuDNN,
  cuBLASLt and driver versions, computed once at startup. A file with another hash is ignored and replaced.
- Writes go to a temp file, then rename. Loaded templates keep their verification state and still get the
  periodic checks.

### 4.8 `PlanFamily`: one interface for every family
```
class PlanFamily {
    // The typed key, the symbols and their values for this job, and the stage inputs as shadow shapes.
    virtual PlanSpec spec(const Stage&, const Gpu&, const std::vector<torch::Tensor>& inputs) const = 0;
    // Runs the model code once inside a PlanTrace (every alternative: resident, streamed, tiled).
    virtual void trace(const PlanSpec&, PlanTrace&) const = 0;
    // The per-job parts: retained components, prepared models, LoRA factor owners, host owners.
    virtual void finish(std::vector<StageResourcePlan>&, const Stage&) const;
};
std::vector<StageResourcePlan> plan_stage(const PlanFamily&, const Stage&, const Gpu&, inputs);
```
- `plan_stage` is the only entry point: spec → cache → evaluate, or trace → verify → finish.
- `finish` replaces the three "attach the owners" copies.
- Implemented once each for SDXL (CLIP, denoise, VAE), Anima, MOSS, H3, LTX, upscaler, bgremover, embedder,
  text embedder, tagger and training.
- `prewarm_h3_dit_resource_plan` is deleted: with a template the DiT's plan is an evaluation.

## 5. What is not known yet (stated, not guessed)
- **How much of each build is operator setup.** The LTX VAE numbers show trace time dominating there. For H3
  and SDXL the split between tracing and cuDNN/attention preparation is not measured. A new exact geometry
  still pays its operator preparation once per binary and card model; 4.7 keeps it across restarts.
  **Step 0 of the work is to measure this split per family** (timers around the existing builders on Glucose,
  no behaviour change), so the first families converted are the ones that pay most.
- **Evaluation time.** Estimated at microseconds to a few milliseconds from event counts. A tiled VAE
  candidate with thousands of tiles is the worst case; repeat regions exist to keep it small. Measured in the
  tests.
- **How far each family generalises before conversion.** Unconverted size reads pin a template or send its
  key to the exact tier. The log names each such place (R5), which is the conversion work list.
- **Meta autograd for training traces** is not examined. Training stays on the exact tier in this design.

## 6. Not in this design
- **Static offset planning** (assigning workspace offsets ahead of time from the known event list, to reduce
  fragmentation). Templates make it possible. It is a separate change with its own design.
- **Buckets of any kind,** and planning at an upper bound.
- **c10 symbolic sizes** (`SymInt`/`SymNodeImpl`) anywhere in the engine.

## 7. Order of writing (one pass, with the rest of the plan, after sign-off)
0. Measure the trace/operator-setup split per family on Glucose (timers only).
1. `SizeExpr`, `Dim` and the accessors, `PlanTrace` with the observer, the shape rules, repeat regions.
2. `PlanTemplate`, `PlanKey`, `PlanCache` (both tiers, R1-R5, the disk store), `PlanFamily`, `plan_stage`.
3. Every site in §0 moved onto `PlanFamily`, each key reduced to typed fields. Deleted:
   cached_resource_plans, Stage::resource_cache_, generate_plan_signature, the per-site key code,
   ResourceLiveness' simulation copy, the H3 prewarm, 85ad69c6's bucket logic.
4. Model code converted to `Dim`, in the order step 0's measurements give: H3 (DiT, VAE decode), LTX (VAE
   decode, DiT), SDXL (denoise, VAE), MOSS, Anima, the standalone models. Training on the exact tier.

## 8. Tests (in plan section 5, after the audit)
- **Agreement:** for each family, template answers against full traces across the prod size, frame, token
  and step distributions of §1: never under, at most 32 MiB over, equal event counts.
- **Plan builds:** traces per op over a testset run and a prod-shaped run. Target: traces only on a new code
  path or a symbol's first variation.
- **Time to plan:** stage Ready to plan, per op, against the §1 numbers. Evaluation time per template.
- **Safety:** a deliberately unconverted size read is caught by R3 and falls back to the exact tier.
- **Disk:** a restart reloads templates and operator plans; a changed binary drops them.
- **End to end:** the canonical testset unchanged; no OOM and no placement change that reserves more than
  before.

## 9. For the owner's sign-off
1. The mechanism: our own symbolic layer over concrete traces (sections 3 and 4), in place of c10's.
2. The tolerance: never under, at most 32 MiB over.
3. Step 0: timers on Glucose to measure the trace/operator-setup split.
4. Static offset planning stays out (section 6), unless wanted.
