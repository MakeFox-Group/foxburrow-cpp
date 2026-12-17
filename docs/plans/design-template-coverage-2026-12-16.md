# Template coverage and the known-issue list (2026-12-16)

The design includes searching every bit of code for duplication and correcting it: each fix below first
searches the tree for every other site of the same pattern and converts all of them, reusing the existing
mechanism (fb:: helpers, plan rules, PlanBook, plan_repeat) rather than writing a sibling.

## Owner directives this design answers (2026-12-16)

- "MOSS stage is marked exact-only before the mask code, so it never becomes a reusable template > isn't
  this a BAD thing?" Yes. An exact-only key gets a full trace at every new size: slower plan builds, which
  this system exists to remove. A degradation is a defect, never "safe".
- "You have to be building the PERFECT and BEST version of this."
- "Do not leave open items. If you find an issue or bug, stop everything and fix ALL issues before the next
  build and tests." / "Tests running while bugs exist are wasted."
- "Do not bypass or work around issues; you must always be working FORWARD to the best possible design."
- "These rules must also go into the design file." (They are here and in the unified plan-system design's
  owner rulings.)
- Targeted tests per fix; the full canonical set only at milestones.

So: no build and no test until every item below is fixed. Each item gets its research written here first,
then its fix, then one build, then targeted tests.

## The known-issue list

Each item: what, where, root cause (when known), the forward fix. Status: RESEARCH, DESIGNED, FIXED.

### A. Templates the compiler rejects

A1. H3 VAE decode: "R2: allocation 711 (7340032 bytes) made by aten::bmm inside aten::linear is no output's
    storage". Reproduced by tools/testset/target_h3_vae.ini (2 jobs, 33 s). Site: minimax_h3_vae.cpp:489,
    `x_embedder->forward(z.flatten(2).transpose(1, 2))`, a linear on a transposed (non-contiguous) [B, N, C]
    input. LibTorch's linear sends it to matmul, which does not fold it into one mm but runs bmm on the
    strided operand. The plan rules (plan_rules.cpp: linear, matmul, bmm) do not model that path's result.
    FORWARD FIX: the rules follow LibTorch's own matmul decomposition (not a .contiguous() at the call
    site, which would change the kernel and the output bits). Status: RESEARCH.

### B. Keys marked exact-only (each a lost template)

B1. moss_pipeline.cpp:1995 "a MOSS init latent from a source picture". RESEARCH.
B2. moss_pipeline.cpp:2398 "the MOSS decode's inpaint paste". RESEARCH.
B3. anima_pipeline.cpp:1104 "an Anima init latent from a source picture". RESEARCH.
B4. anima_pipeline.cpp:1263 "Anima regional prompting". RESEARCH.
B5. anima_pipeline.cpp:1730 "the Anima decode's inpaint paste". RESEARCH.
B6. cosmos_dit.cpp:245 "Anima regional cross-attention". RESEARCH.
B7. pipeline.cpp:2608 "SDXL full-res inpaint paste-back reads the request's size". RESEARCH.
B8. sdxl_resource_plan.cpp:289 "a non-contiguous SDXL VAE source". RESEARCH.
B9. h3_resource_plan.cpp:149 "a non-contiguous H3 input". RESEARCH.
B10. h3_resource_plan.cpp:679 "H3 attention profile or window simulation". RESEARCH.
B11. h3_resource_plan.cpp:687 "H3 VDN attention (an experiment)". RESEARCH.
B12. h3_resource_plan.cpp:709 "H3 Veda sparse attention (data-dependent kernels)". RESEARCH.
B13. ltx_resource_plan.cpp:146 and ltx_dit.cpp:1752 "LTX CUDA graph: the capture layout is the job's sizes".
     RESEARCH.
B14. attention_plan.cpp:584 "the math attention backend is planned with plain sizes". RESEARCH.
B15. attention_plan.cpp:586 "empty attention is planned with plain sizes". RESEARCH.

### C. The compiler accepts a wrong template silently

C1. An allocation that follows the picture can be recorded as a constant (the SDXL VAE upsample's
    scale-factor output, fixed in 8d38d78b) and is caught only by R4 at the next size. FORWARD FIX: the trace
    knows when an operator whose inputs carry symbolic sizes produces an output with no symbolic size; that
    is an unexplained shape, refused at trace time, so no such template is ever stored. RESEARCH.

### D. Items earlier audits "accepted" (each is a defect to fix)

D1. Gpu::claim_tag_stage (gpu.cpp) still plans on the scheduler thread outside PlanNoTraceScope; tag
    stages are placed outside the plan workers. RESEARCH.
D2. A card the workers passed over (another job's reservation) offers no plans, so "won't fit" and the
    reroute wait until it frees. RESEARCH.
D3. ask and placement can disagree about a card within one tick: one extra pass. RESEARCH.
D4. Composite give-up warning repeats once per job end; a key that moves faster than its build gets about
    one build per job end. RESEARCH.
D5. Books and the memo keep operator plans across a card reset. RESEARCH.
D6. The templated tier under the scope answers only from the memo or a book, so a new size waits for a
    worker build. RESEARCH (is a variant evaluation off the scheduler thread the forward design?).
D7. The upscaler offers tile alternatives halved down to 1 px. RESEARCH.
D8. The tagger seat sweep costs about 2 s per seat sizing. RESEARCH.

### E. Other bugs in the burrow seen this session

E1. H3 VDN planning bug (recorded earlier as out of scope). RESEARCH.
E2. Maltose cuMemAlloc OOM (recorded earlier as out of scope). RESEARCH.
