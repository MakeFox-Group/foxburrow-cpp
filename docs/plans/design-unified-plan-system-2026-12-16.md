# One plan system for every family (design, 2026-12-16)

Owner's orders, 2026-12-16:
- "Re-assess the entire plan system as it exists now across all families."
- "It should be buckets all the way through. 10 steps, 20 steps, 30 steps, the common values only, image and
  video dimensions in common shapes."
- "The entire plan system should become a single unified class or set of classes, abstracted enough that it
  can be used for all families we support."
- "If there are risks, you research."

This design replaces section 1 of plan-builds-loader-2026-12-16.md. It is written in the same single pass as
the rest of that plan, audited with it, and tested with it.

## 0. Duplication search (the design includes searching every bit of code for duplication and correcting it)

Every resource-plan site in src/ was read on 2026-12-16 (`grep -n "shared_resource_plans(\|cached_resource_plans(\|shared_model_plans("`).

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

**Three post-lookup "attach the owners" copies.**
- `shared_model_plans` (prepared models, retained components);
- diffusion_text_resource_plans (LoRA factors);
- the image family's host-owner attachment.

**One ad-hoc plan path outside any cache scheme:** `prewarm_h3_dit_resource_plan` (std::async in
H3TextEncodeStage::run).

All of the above become the classes in section 3. No other plan path survives.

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

### Prod traffic

Last 150k queue rows, finished jobs, read 2026-12-16.

**Steps:**
- TXT2IMG: 31 distinct values. 20 (58k), 30 (22k), 50 (12k) and 40 (6k) are 93%.
- IMG2IMG: 20, 18, 30, 50.
- Hires: always 15. Video: always 8.

**Sizes:**
- TXT2IMG: 145 distinct. 1024×1024 (35k) and 640×768 (28k) are 60%; next are 768×1024, 1024×768, 1024×800,
  640×640, 720×720, 1536×1024, then a long tail of 1024×N and near-squares.
- IMG2IMG: 164 distinct.
- Hires: led by 2048² (15k), then 992×1200, 1296×1536, 1280², 1536×1024.
- VIDEO: 181 distinct, led by 536², 488×592, 704×416.

## 2. Research (2026-12-16): the risks, and what the field does

**Picking buckets.** Production servers plan and capture per bucket and pad up to the nearest bucket. The
buckets come from the observed traffic distribution, not a power-of-two ladder; rare shapes beyond the
largest bucket fall back to a slow path. Diffusion servers pin graphs to declared warm-up resolutions,
because a new resolution mid-serving causes latency spikes. Sources: NVIDIA's CUDA Graph best practices, the
vLLM cudagraph dispatcher, SGLang diffusion breakable CUDA graphs, vLLM-Omni shape bucketing.

**Planning at an upper bound.** A dynamic shape is planned at its upper bound and run at its real size, sliced
or padded (Nimble, MLSys 2021; TVM Relax, 2023; ExecuTorch's memory planner resolves symbolic dims to
upper-bound integers). TensorRT does the same: one engine per optimization profile (min/opt/max), kernels
valid across the range, device memory sized for the worst case. NVIDIA staff concede that worst-case sizing
is a simplifying assumption that is not always valid.

**The furthest the field goes: symbolic shape planning.** Relax plans memory with symbolic shapes; SoD2
(ASPLOS 2024) derives shapes as functions of symbolic dims, saving up to 88% peak memory, with Stable
Diffusion among its models. Both work at the compiler-IR level. Our planner is a meta-tensor trace over eager
LibTorch, so symbolic planning would mean a new tracer. **Not built:** buckets give the same reuse with the
tracer we have.

**Operators across shapes.** cuDNN frontend 1.x has dynamic-shape graphs with a kernel cache, and "override
shapes" let one execution plan serve several shapes. Its docs warn that workspace can differ per shape and
must be queried for the real shape before allocating it.

### Risk found in our code (read, not assumed)

**Execution needs every operator's plan to match its EXACT geometry:**
- convolution: convolution_plan.cpp:844, throws "convolution geometry omitted from stage plan";
- attention: attention_plan.cpp:533 and :569, "attention geometry was not declared before stage admission";
- NVFP4 GEMM: nvfp4_native.cpp:229 (m, n, k);
- Sage (sage_resource_plan).

A plan traced at a bucket's shape carries the bucket's operator plans, so a job running at its real shape
throws. **Commit 85ad69c6 (H3 128-token and LTX 1,024-token buckets) has exactly this flaw:**
- H3's joint attention has text_bucket + video rows tokens, while the job runs at text_tokens + video rows;
- LTX's cross-attention keys are the bucket context, while the job runs at the real context.

It has not been built or deployed. It is reworked under section 3.4, not reverted: the buckets stay, and
operator binding moves to run time.

## 3. The design

### 3.1 `PlanCache`: one burrow-wide cache (replaces both caches)
- Holds the entries, guard checks, deferred checks (DeferredPlanChecks) and the never-share list, as
  `ResourcePlanCache` does now.
- Its persistence is the disk store written for 1b (plan_cache_store): <cache dir>/plan_cache.tsv, one build
  hash over the binary, every mapped library and the CUDA/cuDNN/cuBLASLt/driver versions, computed once at
  startup. Lines of another hash are dropped when the file is compacted at start.
- A key goes to disk only once it has been reused, so one-off shapes never fill the file.
- `Stage::resource_cache_` and `cached_resource_plans` are deleted. Training, SDXL CLIP and the no-job paths
  use PlanCache.

### 3.2 `PlanKey`: a key built only from typed fields
- **Always present, added by PlanKey itself:**
  - the family and op;
  - the card's model (kernel_tuning::card_model), not its index or UUID, so identical cards share a plan;
  - the workspace grant;
  - cuDNN determinism and TF32, cuBLAS TF32;
  - the weights' LAYOUT hash (names, shapes, dtypes), never contents, labels or LoRA bytes.
- **Added by the family, through typed setters only** (`shape(name, tensor)`, `count(name, n)`,
  `flag(name, b)`, `choice(name, enum)`): what that op's trace reads, and nothing else.
- There is no free-text setter, so prompt text and settings cannot leak in. `generate_plan_signature` is
  deleted.
- A field a plan really does read but the key leaves out is still caught by the guard check (3.5).

### 3.3 `PlanBuckets`: one bucketing policy for every family
- **Steps and forward counts:** not in any key. Every family's trace sets `forward_count` from steps and reads
  steps nowhere else. `PlanFamily::finish` sets the job's real count after lookup, which is exact and never
  rebuilds.
  - The implementation must verify, per family, that the trace covers one forward and that
    operator_invocations / compute_operations are per forward.
  - A family whose trace does read steps (a sampler history that grows with steps) uses the common-value step
    buckets instead: 10, 20, 30, 40, 50, then rounding up to a multiple of 10.
- **Image sizes:** a common-shape table per family (SDXL, Anima, MOSS, hires), taken from the prod data in §1.
  - Any other size rounds up to the smallest table shape that covers both dimensions, at most a fixed area
    ratio larger (the ratio is set from the over-reserve measurement in §5).
  - Past that, the size rounds up to a coarse grid (128 px a side).
- **Video sizes and frames:** the same, per family (H3, LTX). Frames round up to the common durations.
- **Text tokens:** H3 DiT 128, LTX DiT 1,024 (measured; owner-approved). Text encoders keep exact keys
  (cheap: ~15 ms).
- **Batch:** exact.

### 3.4 Operators bound at run time, inside the funded budget
- A bucket plan is a BUDGET: bytes, tiling, streaming and backend choices.
- **Operator plans are bound to the real geometry when the stage runs:**
  - In convolution_forward, managed attention, NVFP4 linear and Sage, a geometry missing from the committed
    plan is no longer an error when the plan is a bucket plan. It is prepared on the spot from the
    per-geometry operator caches (prepare_convolution / prepare_attention / prepare_linear /
    prepare_sage_attention), with the workspace limit set to the committed plan's library_workspace_bytes.
  - Attention keeps the bucket plan's backend.
  - The binding is cached per geometry, as those prepare functions already do.
- **The run time stays inside what was funded:**
  - the workspace limit caps library workspace;
  - activation bytes are monotone in the token count and pixel area for every op traced (each op's tensors
    scale with its dims);
  - the fits check (3.5) verifies this on real jobs rather than assuming it.
- Exact (non-bucket) plans keep today's strict rule: a missing geometry throws.

### 3.5 The guard check becomes a fits check for bucket plans
- On a key's first reuse and every 64th after (as now, deferred until the stage has its plan), the job's REAL
  shape is traced.
- **For a bucket plan,** every field of the real-shape plan must be ≤ the bucket plan's: durable, workspace,
  output, activation, retained input, external and graph bytes, and H2D.
- **For an exact plan,** it must be equal (as now).
- On a failure: an error log, the job keeps the larger plan, and the bucket key is never shared again.

### 3.6 `PlanFamily`: one interface for every family
```
class PlanFamily {
    virtual PlanSpec spec(const Stage&, const Gpu&, const std::vector<torch::Tensor>& inputs) const = 0;
    // (key fields through PlanKey, bucketed inputs through PlanBuckets, whether the plan is a bucket plan)
    virtual std::vector<StageResourcePlan> build(const PlanSpec&) const = 0;   // the meta trace
    virtual void finish(std::vector<StageResourcePlan>&, const Stage&) const;   // per-job parts
};
std::vector<StageResourcePlan> plan_stage(const PlanFamily&, const Stage&, const Gpu&, inputs);
```
- `plan_stage` is the only entry point. It runs spec, looks up PlanCache, builds on a miss, schedules the
  fits/guard check and runs finish.
- `finish` applies the per-job parts: the real forward count, retained components and prepared models
  (shared_model_plans' attachment), LoRA factor owners and host owners. This one function replaces the three
  copies.
- **Implemented once each for:** SDXL (CLIP, denoise, VAE), Anima, MOSS, H3, LTX, upscaler, bgremover,
  embedder, text embedder, tagger, and training (SDXL and Anima segment, text, latents, preview, validate).
- The H3 prewarm calls plan_stage. The std::async stays only as the thread it runs on.

## 4. Order of writing (one pass, with the rest of the plan)
1. PlanKey, PlanBuckets, PlanCache (with the disk store), PlanFamily, plan_stage.
2. Run-time operator binding (3.4) and the fits check (3.5).
3. Move every site in §0 onto PlanFamily, with each key reduced to what its trace reads. Delete
   cached_resource_plans, Stage::resource_cache_, generate_plan_signature and the per-site key code. Rework
   85ad69c6's buckets through PlanBuckets.
4. The common-shape tables from the §1 prod data.

## 5. Tests (in plan section 5, after the audit)
- **Over-reserve per bucket:** on Glucose, a real-shape trace against a bucket trace for the top shapes of
  each family; this sets the area ratio in 3.3.
- **Plan builds:** builds and reuses per op over a testset run and a prod-shaped run. The target is builds
  only on first sight of a bucket.
- **Run-time binding:**
  - every family runs at shapes inside a bucket, with none of the "omitted from stage plan" errors;
  - the fits check passes;
  - no OOM.
- **Disk cache:** a restart reloads the plans; a changed binary drops them.
