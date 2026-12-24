# One plan system for every family (design, 2026-12-16, third version: INCOMPLETE, see Remaining work)

**Status: INCOMPLETE. Not every question in "Open questions" is answered by measurement yet ("Remaining
work" lists what is left); the design is not presented to the owner until every one is. The plan system is
being built: the owner ordered the build after the third audit pass (2026-12-16), in full, in one pass,
with audits at milestones, the binary built only when finished.** Remaining work items that are measurements
continue beside the build. The one engine behaviour change
made for this design is the H3 tiling the owner accepted for a visual A/B (Q-H, commits 04269546 and
6716034f); the trace capture used by the proofs (`plan_trace_dir`, §13.1) is an existing diagnostic, off in
service. Every discovery is written into this file the moment it is made (owner, 2026-12-16).

**12-17 ~19:00: owner ordered glucose back into prod; workers id 43 set enabled = 1 (build 43, conf/foxburrow.ini);
owner reloads the bot. Item 1 CLOSED (owner: decided, equal-stride tiling stays until the owner reports an issue).**
- [x] **E7** (FOUND ON PROD 12-17 19:39, glucose's first hour back) h3_dit_sample at 768x1344 (second pass, VDN
  attention): "template discarded: R2: allocation 742 (21823488 bytes) made by aten::empty inside aten::matmul is
  no output's storage". H3 VDN's batched matmuls on a transposed operand (readout = q @ state^T and kin) take
  _matmul_impl's batched path, whose reshape of the expanded operand cannot view and copies: a temporary inside
  the ruled aten::matmul, which R2 refuses (the job ran on an exact trace: correct, but every such job traces).
  Rejected: aten::matmul transparent (its children would take LibTorch's plain integer sizes, computed inside
  _matmul_impl, as constants: a template wrong at other sizes). FIX (81db2f73): fb::matmul (every engine site
  calls it; no direct at::matmul exists) runs LibTorch's whole _matmul_impl on Meta, operator for operator with
  Dims (LinearAlgebra.cpp:1921-2190 at cf30153c: dot; mv; vector @ matrix; should_fold's fold to one mm/mv, its
  stride test and empty case as guards; the batched path's infer_size broadcast, expand, reshape, bmm,
  _unsafe_view as a view), so every size is a formula and the copy is the ruled reshape's own output. Rules for
  aten::mv and aten::dot. plan_rules_check: every branch a case (matmul_4d_t is the prod failure), plus
  check_matmul_reference (the decomposition's output layout against LibTorch's own matmul on CPU tensors, whose
  _matmul_impl is CUDA's). Calls with an operand requiring grad keep LibTorch's matmul (its rule; R2 refuses).
  E7 FOLLOW-UPS (audits 65-67): no Meta kernel for aten::dot in stock LibTorch: dot_meta (CUDA dot_cuda's checks,
  one 0-D output; 3d142d79); the fold's a.t() operand and transposed-copy output dropped (reachable only through
  requires_grad, which keeps LibTorch's matmul; dd549491); view_strides lacked ATen computeStride's empty-tensor
  branch (TensorUtils.cpp:337-359: an empty tensor always views; 1dc48b90); cases for the vector bmm path, the
  fold with b larger, the empty fold, empty reshape/view at other ranks. plan_rules_check PASSED (214 cases,
  5,107 comparisons, 432 against LibTorch's matmul). Glucose restarted on 1dc48b90 at 20:01 (owner 12-17: free to
  restart glucose while it serves prod). E7 CLOSED.
  PROD HOUR 1 (glucose, 19:30-20:10, build 43): 1 discard (E7, fixed), 0 other [error] lines; every other op went
  from full traces to template answers with none discarded: h3 (dit 2 template / 9 trace, vae 2/6, image encode
  5/1), moss (dit 3/7, vae 4/6), ltx (text encode 30/4, vae 12/32), sdxl (vae_decode 155/661, vae_encode 32/300,
  denoise_base 4/31), upscale rrdb 2/4. The tagger: 5,040 answers, p99 0.048 ms. Coverage fills per key as R3
  designs it; read on from logs/plan_snapshots/10.0.2.50.jsonl.
- [x] **E8** (FOUND 12-17 20:32, round 38b: the owner ordered every prod kind proven on glucose, and glucose had
  never served EMBED or BGREMOVE: the embedders copied from maltose, sha256-verified, [dirs] embedders added) every
  qwen3_text template discarded: "operator aten::norm has no shape rule" (text_embedder.cpp's unit vectors). CUDA's
  aten::norm is a thin wrapper: norm_out = at::linalg_vector_norm_out (ReduceOps.cpp:1558-1588 at cf30153c, its own
  comment: "We should swap those by linalg_vector_norm"), and linalg_vector_norm is ruled with its CUDA staging
  mirrored (reduction_plan.cu). FIX (5c461ff5): every engine norm calls at::linalg_vector_norm (text embedder, LoRA
  DoRA weight norms and max-norm constraint, training's adapter norm, RMS, gradient clipping); plan_rules_check
  l2_normalize. Round 38 otherwise: 19/19 gemma4 vision embeds (6 sizes), bgremove (7 prod sizes, one exact plan
  as designed), upscale (6 prod sizes): 0 errors, 0 discards; the 18 text embeds first failed on the TEST HARNESS
  (it attached an image to every embed; fixed), then passed 18/18 with the discard above.
  PROVEN (round 38c, glucose on 5c461ff5, plan_rules_check 216 cases / 5157 comparisons PASSED): 18/18 text
  embeds, 0 errors, qwen3_text 23 template+verify, 11 traces (first shapes), 0 discards. Audit 68: no defects;
  its nit (the check case's placement) fixed bbe1c97c; tools' Tensor::norm calls are real-tensor checks, not plans.
  Training (Anima and SDXL, runs 308/309 on the test bot, 12 pictures, 1 epoch) started 12-17 ~20:50 to prove
  the training path on this build.
  PROVEN 12-17 ~21:00: both Finished on Glucose, 0 errors. Anima 24/24 steps (20 s, loss_ema 0.147), SDXL 12/12
  (39 s, 0.111). Every train op on the exact tier as designed (train_anima_encode_latents 8, train_sdxl_cache_latents
  7, segment/cache_text/preview/preview_decode 1 each: "exact: a new binding"). The 56 sdxl vae_encode traces of the
  latent caching are first sightings on a fresh build's store (one per tiling candidate x bucket structure; 4
  template fills for later buckets), not a defect.
  Prod window 20:02-21:00 (liveread2): discards only E8's four; sdxl vae_decode's 140 first traces after the 20:01
  new-build store wipe are one per (structure x tile candidate): prod requests differ in hires, inpaint and
  cross-card source; round 37's 80 SDXL jobs of many sizes filled one template per tile key 18 times each. Lines
  logged in threes are single-flight waiters (one trace, count_trace inside once()).
  MEASURED (12-17, hook review): the 56 vae_encode "no variant yet" traces all fall in 20:37:2x on cuda 1: the
  latent caching planned 7 bucket sizes at once, and every tile key (7 keys x 7 sizes, 4 and 3 for tiles 96 and
  64) traced each size before any variant of it existed. Single flight is per binding (memo key), by design: a
  second binding waiting for the first variant would still be traced in full by R3 (a symbol's values, under 8
  verified), so the concurrency moved those traces earlier and added none.
  MEASURED (12-17): SDXL text_encode never answers from a template on prod (22 "no variant yet" in 19:30-20:20;
  today 143 traces at 58 ms mean, 52 template+check at 43 ms). Its key holds the prompt structure (prompt count,
  chunks per prompt, per chunk the token count, TI overrides and emphasis-rows flags): every chunk is 77 tokens,
  so the structure fixes every size and §7's chunk symbol C is not used. Each new prompt structure costs one
  58 ms trace, then the store answers it for the build's life. Kept: making C a symbol needs a chunk loop whose
  bodies vary per chunk (overrides, emphasis rows), so a loop template would split into per-chunk variants anyway;
  the cost is a fraction of a percent of an SDXL job and bounded by the distinct prompt structures. §7's row is
  amended to "structure: prompt count, chunk counts and per-chunk flags (no symbol)".
  plan_snapshot.sh (tmux plansnap) had stopped after 19:19; restarted 12-17 20:44 local. Items 3-5, 8, 9, 11 and
  12 close on that record (STATUS 16:05): discards are 0 on prod since E7 and E8; their full traces' settling is
  read once glucose's new store (build 5c461ff5, 20:36) has a day of traffic. Prod 02:31-02:44 UTC on glucose:
  44 jobs (16 TXT2IMG, 8 IMG2IMG, 20 VIDEO), all FINISHED.
  ALL PROD KINDS NOW PROVEN ON GLUCOSE except Z-Image and Flux (owner: not used): SDXL, Anima, MOSS, H3, LTX,
  tagger, text embed, vision embed, bgremove, upscale, training.
- [x] **E9** (FOUND 12-17 ~21:30 local, glucose's /plan after an hour of prod video: h3_dit_sample one key, four
  variants, each new video size "no variant applies: guard 19 / guard 10 does not hold"; the ninth variant
  discards the key, plan_cache.cpp:1206). plan_eval_bench --guards (new) on the live store: guard 19
  "cond + video.2*floor(h/2)*floor(w/2) <= cond + 41038" and guard 10 "3939648 <= video numel + audio numel", the
  right sides the traced job's numbers (142*17*17 and 24*142*34*34): a frozen video length. CAUSE: H3's ER-SDE and
  LCM samplers (h3_integrate_latents, minimax_h3_pipeline.cpp; prod's turbo H3 samples with LCM) packed video and
  audio into one row and split it at x_v.numel() / input.size(1) read plainly, and the file was not in
  FB_PLAN_CHECKED_SOURCES, so the S1 size check never saw it. FIX (aee80145): the split through fb::shape, numel,
  narrow, reshape; every other read in the file through fb:: (host pictures weight_sizes, real-run values
  raw_size, reference grids floordiv(fb::dim)); the file added to the checked list; plan_rules_check
  packed_row_split. FOLLOW-UP: every src/ file outside the checked list scanned with the same matcher
  (75 .cpp files with plain reads; a detector over the live store's guards for "formula == traced constant"
  found E9 and E10 only; the rest are plan machinery, loaders, host preparation and exact-tier training).
  PROOF owed: round 39 (fb_round39_h3lcm, 3 H3 LCM sizes) on the E10+E11 build.
- [x] **E10** (FOUND 12-17 on round 39's guards: h3_text_encode one template per prompt length, guard
  "rule aten::view: 8192*(piece.0 + piece.4) + C == <constant>"). CAUSE: nvfp4_w4a16_linear (src/nvfp4_w4a16.cu,
  H3's Qwen text encoder's W4A16 linears) read the input's sizes plainly and built its Meta output with
  at::empty/reshape, freezing the traced token count; the .cu file escaped S1 twice: it was not listed, and
  clang-query without CUDA's headers parsed no CUDA source at all (0 matches, a silent pass). FIX (60059bb1):
  sizes through fb:: (weight_sizes for the packed weight, gemm_rows, Dim M, fb::empty/reshape; M.value() only
  for the real launch); the S1 check parses CUDA sources' host code (--cuda-host-only, --cuda-path from
  CMAKE_CUDA_COMPILER, CCCL include) and FAILS a source that does not parse (17b63041, audit 71: here-string
  grep, CCCL by glob, rule names interned in the trace). Every unlisted src/*.cu scanned with the CUDA flags.
- [x] **E11** (FOUND 12-17, the same scan's templated-path files): the Brownian tree's noise shape and W slab
  (SDE samplers: x_like.sizes().vec()), the taggers' attention and pools (SigLIP, JTP-3, Hydra 3.5), CLIP-L/G
  attention and positions, dit_common's timestep pad read sizes plainly. FIX (49424661): all through fb::
  (Shape-typed tree, fb::randn/empty/zeros; host preparation as weight_sizes; NaFlex's batch loop pins B);
  the seven files added to FB_PLAN_CHECKED_SOURCES. Left unchecked by design (never traced): gemma4_vision
  host decode, text_embedder/diffusion_text_model loaders, upscale_op's real-run reporting, anima_image's host
  mask, prompt_embeddings' file reader, image_ops' bgremove host prep (exact tier).
- [x] **E12** (FOUND 12-17, the CUDA scan: 19 unlisted .cu files with plain reads, 11 with Meta branches:
  group_norm_nhwc, anima_fused, moss_kernels, fp8_quant, int8_convrot, h3_vdn_kernels, ltx_pixel_norm,
  fused_norm, reduction_plan, nvfp4_quant; training kernels exact tier). Most reads are kernel launch geometry
  (only on real tensors: they sit beside data_ptr, which a Meta tensor refuses); the rest are entry checks before
  the Meta return (geometry bounds checked at the TRACED size only: a later larger size passes the plan unchecked
  and fails its index-range check at run time) and a few Meta allocations. DESIGN: (1) a new accessor family
  fb::launch_sizes / launch_numel / launch_strides (plan_access.hpp): a kernel launch's geometry, plain reads of a
  real tensor that REFUSE a Meta tensor, so they can never feed a template, and S1 can cover the whole file;
  (2) every pre-Meta read through fb::dim / shape / numel, the geometry bounds as Dim comparisons (guards: a
  template serves only sizes the kernel's index range takes); (3) every such file into FB_PLAN_CHECKED_SOURCES.
  Also: the S1 parse test missed errors at a line's start (' error:' needed a leading space); it now matches
  them, filtering only clang's "unknown argument '-forward-unknown-to-host-compiler'" (an nvcc flag in
  compile_commands.json, ignored by the parse).
  E9-E12 PROVEN (round 39, glucose on d000b7ed after audits 71-76; plan_rules_check PASSED): 3/3 H3 LCM jobs
  ok, 0 errors, 0 discards. h3_dit_sample and h3_text_encode answer new sizes and prompt lengths by
  template+verify; no stored guard compares a formula with a traced constant. The two refusals left were not
  frozen sizes: E13 and E14. E9, E10, E11, E12 CLOSED.
- [x] **E13** (FOUND 12-17 reading round 39's refusals: "guard 0 does not hold at foxburrowd+0x10fe261"
  resolved by addr2line to the unfold rule, the VAE's guards to VmmSpace::init and a string helper). CAUSE:
  code_location printed the address less dladdr's dli_fbase, which is where the module's first segment is
  mapped (0x400000 for foxburrowd, a non-PIE EXEC), not its load bias, so every printed site was 0x400000
  short. addr2line wants the address less link_map::l_addr (0 for an EXEC, the base for a PIE or a shared
  object): dladdr1(RTLD_DL_LINKMAP) [man7.org/linux/man-pages/man3/dladdr.3.html]. FIX (b277c42d). Read with
  the fix, text encode's guard 0 is `piece.0.ids.0 <= 64` at nvfp4_w4a16.cu:343, the W4A16 GEMM's skinny-M
  kernel choice: a real decision, two variants by design. stable_site (the branch identity) is unchanged in
  meaning (still one number per site per build).
- [x] **E14** (FOUND 12-17, round 39: h3_vae_decode at 704x416 "guard 20 does not hold at rule aten::narrow",
  `28 <= latent.3`). Every tiled decode's template split by tile count (SDXL's stored vae_decode variants
  too: `16 <= source.3`, a third tile's start). CAUSES, three: (1) a rule's bounds precondition recorded in
  each middle pass carries that pass's constant start (i * stride), true only at counts that reach pass i,
  though the template folds every middle pass into one body (and the passes plan_repeat skips record no
  guards at all); (2) the tail's start was the constant (N-2) * stride of the traced count N, so its bounds
  held at N and above only; (3) tile loops are exact up to 4 tiles, i.e. up to 3 repeated passes (a tile loop
  runs count - 1 passes plus the last tile; MEASURED: every stored h3_vae_decode template, "head 3 no middle"
  at 4 tiles; decide folds when h + t + 2 <= passes, and H3's passes differ at both ends), and H3's two nested
  axes multiply as one key: prod's 19 decode sizes on glucose already give 8 (rows, columns) pairs, the limit,
  and every canvas up to the single-pass cap gives 15, past the 8 variants a key
  holds (the ninth discards the template). PRECEDENT: PyTorch's symbolic shapes separate a guard (selects a
  specialisation; a broken one recompiles) from a check that only validates (torch._check, deferred to a
  runtime assert, no recompile) [docs.pytorch.org/docs/main/compile/dynamic_shapes_core_concepts.html]. A
  precondition cannot simply stop being a guard: E10's frozen view size was caught by aten::view's
  element-count precondition. FIX (885ccabf, corrected after audit 77): (1) GuardRecord::precondition
  (RuleCall::require's guards), and a precondition in a FOLDED middle pass (after the represented middle
  pass, before the tail) is not kept: every pass runs the same code, so the represented middle pass records
  the same check at its own position and a frozen size is still caught there (the passes plan_repeat skips
  record no guards at all: the same stance); (2) a tile's start is counted from the front (i * stride) or from
  the end ((count - (N - i)) * stride), whichever narrow bounds hold at more counts (front: counts >= i + 2;
  end: counts >= N - i), so the end form for every tile but the last with i > (N - 2) / 2, the second half
  (with 3 or 4 tiles just the tile before the last; with 2 none: start 0): both equal i * stride at the trace,
  and a position feeds only a narrow's precondition, which chooses no path, so either form is sound and the
  choice only widens the counts a variant serves (plan_tiles and tile groups alike); (3) H3's decode keys each
  axis's EXACT tile count, from the latent's sides x vae_ratio as the decoder reads them: every stored
  h3_vae_decode template on glucose shows each tile loop exact ("head 3 no middle" at 4 tiles), and with two
  rows or more each column's stashed tail is freed in the next row, outside the columns loop (bound_free pins
  it) at any count (a single row's columns loop, or the rows loop, could fold from five tiles: keyed, exact).
  So a key holds one variant per tile-count pair.
  AUDIT 77 (12-17, Sonnet; b277c42d, 885ccabf): no HIGH. Fixed: (MEDIUM) the 4+ class claimed one variant
  for every count from 4, but 4 tiles is an exact loop (and pinning makes every count exact): exact counts
  keyed, tile_count_class deleted; (LOW) the second-half rule could count a head pass from the end: only the
  tile before the last is end-counted; (NIT) the precondition comment. Recorded (LOW): the drop rests on
  every pass running the same code (a require made only in a folded pass would be dropped; the only folded
  tile users are axis_step's and plan_chunks'); stable_site's value changed with E13 (its only stored use is
  the guard_where text, per build hash).
  AUDIT 77's fixes in d2fcc1de. AUDIT 78 (12-17, Sonnet; d2fcc1de): no HIGH/MEDIUM. Fixed: (LOW) "exact at
  any count" holds with two rows or more (the stashed tails pin the columns loop); a single row's columns
  loop could fold from five columns, exact here by the key: comment and text say so; (LOW) d2fcc1de's
  before-last-only rule left a tile group's second-half cells front-counted (refusing smaller counts): the
  rule is now the end form wherever it holds at more counts (audit 77's worry, a head pass end-counted, is
  sound by the precondition argument above: it can only change which counts refuse); (NIT) the key read the
  canvas geometry while the decoder reads the latent: the key now reads the latent's sides; comment typo.
  AUDIT 79 (12-17, Sonnet; affd41fe): no HIGH/MEDIUM; the start rule, its users (every start feeds only a
  narrow's offset: H3 decode, tiled_vae, realesrgan) and the key verified. Fixed: (LOW) the "tile before the
  last always" claim (at 2 tiles it is the first, start 0) and E14's stale "under four tiles" / "at any
  count" text; (NIT) the key now refuses a latent whose sides x vae_ratio are not the canvas the trace's
  window decision reads, or a zero side.
  AUDIT 80 (12-17, Sonnet; 40bd5a0f): no defect in the check (geometry is geometry_for, the full canvas, for
  one-pass and two-pass alike; only H3VaeDecodeStage reaches it, always with the real latent; a throw fails
  the job visibly after 3 replay attempts, never silently). Fixed: "head and tail at least 1" was a measured
  property, not decide's rule (the text now says measured); the redundant zero-side test; comment wrapping.
  E13, E14 PROVEN (round 40, glucose on 40bd5a0f, plan_rules_check PASSED, 7/7 ok, 0 errors, 0 discards):
  h3_vae_decode 704x416 trace then 832x448 template+verify (2x4 rows x columns), 512x608 then 544x544 (3x3),
  768x768 then 736x736 (4x4), 768x512 first of its own. Guard locations now name the right code: the one
  other refusal, h3_dit_sample at 768x768 "guard 39 at foxburrowd+0x128f008", resolves to
  H3MLPImpl::forward, `rows <= 8192` (the 8192-row chunking: one pass or the chunk loop), a real decision,
  two variants by design. E13, E14 CLOSED.
  AUDIT 81 (12-17, Sonnet; dfd0af2d): no code defect (the removed test is subsumed: snap_canvas never makes a
  side under 32). Fixed: the start rule's comment and text (the end form covers the second half of the tiles,
  not only the tile before the last, from 5 tiles), the stale proof-owed line, E14's wrapping, its tile/pass
  units and its 8-pairs clause, the single-row note restored in the key comment. dfd0af2d (comments and the
  subsumed test) and 520a5340 (comments and text) change no behaviour, so round 40 on 40bd5a0f proves the
  shipped code. AUDIT 82 (520a5340): no code change confirmed; fixed the §5.2a tile paragraph's superseded
  "2, 3 and 4-or-more as conditions" (marked superseded by E14) and the P3 window's list of later commits.
- [x] **E15** (CLOSED 12-18: proven by the 03:10 reading: ltx_text_encode 19 -> 0 full traces/h at 100% template share, ltx_connect 19 -> 2/h. FOUND 12-18 01:10 local, the P3 reading of the window on 40bd5a0f: R3 coverage that can never fill.
  0 discards and 0 failures, but 1,748 template+verify against 426 template+check and 1,286 traces in 2 h, and
  per-reason counts that do not climb: "positive.embedding.1 verified at 1 of 8 values" on every ltx_text_encode
  (31 times, 50% share flat: every answer paired with a trace), "moss.latent_h verified at 1 of 8" 65 times on
  repeated 2048x2048 and 1440x1440 jobs, "width verified at 1 of 8" 149.) Two causes, both in R3's rule, not the
  templates:
  (1) THE IMAGE FAMILIES' UNREAD SIZES. image_family_resource_plan.cpp declares one symbol set for every MOSS
  and Anima op (latent, hires, every prompt's token count, references, picture); moss_vae_decode's stored
  templates carry moss.prompt.0.tokens and .1.tokens, which decoding never reads. The design already meant such
  a size to be harmless (plan_cache.cpp C2: "a family size that an op does not read is not refused: the image
  templates share one op's template across such a size's values on purpose"), but the memo key held every
  binding and R3 asked 8 values and the range of every symbol: each new prompt was a new binding (memo miss)
  and the decode's own size, the same 2048 every time, stayed at one value, so every job traced.
  (2) A SIZE THAT NEVER VARIES IN PRACTICE. LTX's padded prompt length is max(1024, tokens)
  (Gemma3Tokenizer::encode, kMinTokens): 1024 on every prompt under it, so positive.embedding.1 could never reach
  8 values while real_tokens moved every job. The same holds wherever a key's traffic keeps one size (a user's
  one canvas) while another symbol moves.
  FIX (written 12-18; as amended by audits 83-84 below): plan_cache.cpp. Each VariantState keeps the variant's
  read_symbols(evaluated) (C2's walk: allocation sizes, loop counts, operator geometry, plan fields, guards; plus
  the division nodes). r3_missing: (a) a symbol the variant never reads needs min(2, legal) verified values and
  the verified range, no eighth: its plans cannot move with it, and the second value (R4 agreeing at both) is
  §4's "R3's second value would catch it" for a dependence the expressions missed; (b) a symbol verified at one value only, asked at that value, is a constant of the key in
  practice (S3's own rule: "a value that is always the same is a constant of the key"): every other symbol's
  coverage was verified at that value, so the variant is exactly as verified as one keyed on it, and a second
  value leaves the range and is traced as before. templated_memo_key: the templated tier's memo key writes "*"
  for a symbol no variant reads once every variant has min(2, legal) values of it and the binding lies inside
  each one's verified range; a variant that does not read a symbol
  answers the same at all its values, guards included, and a later variant reading it brings the value back
  (variants leave only by a discard, which retires the generation). A full trace's own plans stay under the
  job's full key; the variant's answer, R4 just passed, goes under the shared key. ltx_resource_plan.cpp: a
  prompt at the floor keys its padded length (tensor()'s keyed dimension: the length a key
  count, S3); a longer prompt keeps it a symbol under its own key, so the floor's jobs never share R3 state with
  the rare long prompts (with (b) alone, one long prompt would put the length at two values and send every
  floor job back to verifying until 8 lengths).
  Prior art: PyTorch's dynamic shapes specialise a symbol seen at one value (0/1 specialisation and
  `mark_dynamic` only where values vary; https://docs.pytorch.org/docs/main/compile/dynamic_shapes_core_concepts.html),
  and its guards cover only the symbols the graph reads; the memo key's "*" is the same rule applied to an
  answer cache.
  AUDIT 83 (12-18, Sonnet; 0f849b9d): no HIGH. Fixed: (MEDIUM) an unread symbol trusted on two values could be
  answered past what was verified: it now also keeps the verified range (a value past it is traced; no eighth
  value), and the memo stars a symbol only when the binding lies inside every variant's verified range, so a memo
  hit never answers where R3 would trace; (LOW) the shared key is recomputed after the trace's verification;
  (LOW) templated_memo_key stars nothing for a variant whose symbol count is not the request's (no .at() throw
  under the entry lock); (LOW) read_symbols(evaluated) also roots the division nodes (an evaluation reads them:
  R3's entries, a domain that refuses) for R3 and the memo key, C2 keeping the consumed set; (NIT) the read set
  shared, not copied with every variants snapshot; the LTX key flag dropped (tensor() already writes a keyed
  size as a count and a symbol as a choice). Kept: ProgramSite::input is not stored, so a reloaded variant counts
  an input's storage as a read (conservative: more verification, never less); a dependence through a plain
  number is S1's to refuse (raw_size records a guard, which reads the symbol), the periodic check behind it.
  AUDIT 84 (12-18, Sonnet; c8ba922d): no HIGH/MEDIUM. Fixed (7424a577): (LOW) templated_memo_key tests the set
  non-empty before its range (a symbol with no legal value would have read end()); (LOW) the store of a new
  variant's own answer under the shared key removed (a new variant has one verified value of each symbol, so it
  stars nothing but a symbol with a single legal value, which has no other value to serve: the store never
  served another value, as its comment claimed); (NIT) the unread rule tests the
  value count before the range, so its "verified at 1 of 2" reason is reachable and says what is missing; the
  FIX text above corrected (range kept, the evaluated walk).
  AUDIT 85 (12-18, Sonnet; 7424a577, 44b2bae4): no HIGH/MEDIUM, no code defect. Fixed (text only): the
  single-legal-value exception to "a new variant stars nothing"; "two values" written min(2, legal) in the
  memo key's comment and the FIX text; the FIX text reflowed. Kept: a symbol with no legal value reports the
  range reason (no such binding reaches here: plan_stage routes it to the exact tier first).
- [x] **E16** (CLOSED 12-18: proven by rounds 43 and 44: every regional SDXL job planned with no aten::dropout discard. FOUND 12-18 03:10 local, P3 reading on 44b2bae4: 6 DISCARDS, sdxl denoise_base (4) and
  denoise_hires (2), 03:01-03:04, at 1024x1024 and 2048x2048, both cards: "no template: operator aten::dropout has
  no shape rule".) Cause: SDXL's regional prompting (ADDCOL/ADDROW/ADDBASE/ADDCOMM; key flag prompt.regional) runs
  CrossAttention's to_out Sequential whole (unet.cpp: the regional paths keep to_out and the skip apart), and
  to_out's index 1 is ldm's Dropout(0.0): torch::nn::Dropout dispatches aten::dropout even at p = 0 (ATen's
  _dropout_impl returns the input then, but the call is an operator the trace records), and no plan rule covers it,
  so the key went to the exact tier. The fused path (to_out[0] forward_fused) never ran it, so no earlier round
  saw it: no regional prompt was in any testset. FIX (written 12-18): every Dropout(0) placeholder in the engine
  (unet.cpp ResBlock out_layers.2, CrossAttention to_out.1, FeedForward net.1; qwenimage_vae.cpp residual's)
  becomes torch::nn::Identity: no parameters, so the state-dict names and indices are unchanged; inference loses
  a dispatch; the trace records nothing. Not a dropout rule: no engine code calls dropout at a nonzero rate in
  inference (training's rank and module dropout are its own masks, train_state.cpp), and an unused rule is
  dead code. TEST: tools/testset/fb_round41_regional.jsonl (round 42), 12 SDXL jobs: ADDCOL, ADDROW,
  ADDBASE+ADDCOL and ADDCOMM at base and hires; a 2x2 grid with a ratio, ADDBASE, ADDCOMM and per-region
  negatives (the per-region unconditional branch, the base blend, unaligned column spans) at base and hires;
  latent mode (a UNet forward per region) at base, and at hires with ADDBASE and per-region negatives whose
  negative carries ADDCOMM. The regional paths the parser and sdxl_generate_impl have, each at least once.
  AUDIT 86 (12-18, Sonnet; 57feda18): no code defect (state-dict names and indices unchanged, no DropoutImpl
  casts, LoRA maps and the trainer untouched, p = 0 dropout identical to Identity in value, aliasing and
  autograd; qwenimage_vae's run_seq skips any other module; no other dropout on a planned path). Fixed: (HIGH,
  the fixture) the ADDCOMM prompts were written "regions ADDCOMM common", which parses to one region (the common
  text is what precedes ADDCOMM, regional.cpp) and runs the fused path: rewritten "common ADDCOMM regions"; the
  grid, ratio, ADDBASE+ADDCOMM, regional-negative and latent-mode cases added (the round stopped before its
  testset and run again); (LOW) qwenimage_vae's and unet.cpp's comments still naming Dropout; (NIT) the dead
  DropoutImpl exclusion in tools/plan_size_check/size_reads.query.
  AUDIT 87 (12-18, Sonnet; 022c2082): no defect; all 11 jobs traced to more than one region and their paths.
  Fixed: the coverage claim (latent at hires, latent with ADDBASE and per-region negatives, ADDCOMM in a
  negative were not run): a twelfth job covers them, added before round 42's testset read the file; the
  "grid's to_out merge path" wording (the merge runs on every attention-mode regional job); size_reads.query's
  comment still exempting Dropout; unet.cpp's member comment. The comment edits follow round 42's build and
  change no behaviour.
  ROUND 42 (12-18 03:17, glucose on 022c2082, plan_rules_check PASSED; the runner refused video_workers 0, so the
  set ran alone after the restart): 7/12 ok, 5 errors (every hires job), 4 discards. The dropout operator gone
  (no "no shape rule" anywhere); two new defects: E17 and E18.
- [x] **E17** (CLOSED 12-18: proven by rounds 43 and 44: 12/12 regional jobs, every hires one included. FOUND 12-18, round 42: every regional hires job failed in denoise_hires, "convolution geometry
  omitted from stage plan", a blur convolution of [2,1,222,128] with a 95-tall kernel against the plan's
  [2,1,332,192] with 141.) Cause: pipeline.cpp's regional setup built the base pass's masks (build_region_masks
  at H_latent, W_latent) in every stage, the hires one too (resume_mode), which then rebuilds them at the hires
  latent. At run time H_latent is req/8 (the base latent); in the plan's trace it is the stage's own latent
  (metadata_latent_hw, the hires one), so the trace blurred at the hires sizes twice and the run blurred at the
  base sizes first: a convolution the plan never declared. FIX (written 12-18): the base masks are built only
  when the base pass runs (!resume_mode); a hires stage builds its masks once, at its own latent, as the trace
  does. (Latent mode was not affected: its masks are built lazily from the stage's latent and reset for hires.)
- [x] **E18** (CLOSED 12-18: proven by round 44 (build a1c44853, 12-18 03:48 local): 12/12, 4 template answers verified, 0 discards. FOUND 12-18, round 42: 4 discards, sdxl denoise_base regional at 832x1216 and 768x1024, both
  cards, "verification: compute_operations template 78500522007040, trace 78500521481728" (and 59777804620800
  against 59777804304384): the template over by 525,312 and 316,416 operations, 7e-9 and 5e-9 of the total,
  past R4's 1e-9; every byte field agreed, so no replay diagnosis was printed.) The template's compute is the
  trace's with its uses' part replaced by the evaluated uses' (plan_template.cpp: plan.compute_operations -
  traced_use_compute + the uses' sum), so a use whose evaluated work at another size differs from the trace's,
  or work outside a use, shows only here. DIAGNOSIS WRITTEN (12-18, kept: a permanent part of R4's message):
  PlanVariant::evaluate records each use's kind, evaluated geometry, executions and work on request (UseWork),
  and an R4 mismatch evaluates the used variant and the trace's own at the job's bindings and appends
  diagnose_use_work (the uses, by kind and geometry, whose executions or work differ, the first four a side),
  so round 43 names the use. The cause is found from that, not guessed.
  AUDIT 88 (12-18, Sonnet; 69482e08): E17 correct (the base pass runs only outside resume_mode; the hires
  rebuild precedes every reader of the masks in a hires stage; no other H_latent use on the resume path).
  Fixed in the diagnosis before round 43 ran (its build stopped): (LOW) work outside the mapped uses (each
  draft's baseline: the trace's compute less its uses', a constant of the traced size) was invisible, so an
  empty use list could leave E18 unexplained: the message now gives, per differing alternative, the template's
  answer and baseline, the trace's compute, and the trace's own variant evaluated with its baseline; (LOW) that
  last also shows a difference made in the trace-to-variant step, which comparing two variants could not;
  (NIT) the use comparison takes R4's 1e-9 tolerance; include order. Hypotheses the audit ranked (reading only,
  for round 43 to settle): attention uses whose middle-pass geometry differs from the representative pass; the
  query-tile loop's short last tile at token counts not a multiple of 128 (832x1216: 3952 and 988 tokens;
  768x1024 is a multiple, though, and also mismatched); a compile-size baseline. The error ratio between the two
  sizes, 1.660, against the token-count ratio squared, 1.654, points at an attention-like quadratic term.
  AUDIT 89 (12-18, Sonnet; 9736f6b2): no HIGH. Fixed before round 43 ran (its build stopped again): (MEDIUM)
  the per-alternative report fired on any inexact compute and never on invocations or the once-a-stage part:
  it now reports each work field R4 compares (invocations, compute, once invocations, once compute) where R4's
  own rule says it differs, each with its baseline; R4's tolerance is one function, work_differs
  (plan_template.hpp), used by compare_plans, diagnose_use_work and the report; (LOW) a trace variant that does
  not apply prints "n/a", not 0; (LOW) the diagnosis is bounded (it is logged and stored with the discard; its
  final bounds are AUDIT 91's); <cmath> dropped where nothing uses it.
  AUDIT 90 (12-18, Sonnet; c557c0a1): no HIGH. Fixed before round 43 ran (stopped a third time): (LOW, a
  soundness gap R4 always had) a NaN on one side of a work field compared equal (NaN > x is false): work_differs
  now says a value that is not finite equals only the same value, so a NaN differs; (LOW) the invocation
  baselines take evaluate's own clamp (plan - min(plan, traced)); (LOW) the byte and work diagnoses are bounded
  apart (800 and 1,500 characters) so a long byte list never cuts the work report, every cut at a UTF-8
  boundary through one helper, bounded_text, which the trace reason's 400-character cut now uses too (it had
  its own copy), and the exception text is bounded. Kept: {:.0f} printing (work is integer-valued; R4's 1e-9 of
  a stage's 1e13 operations is 1e4, far above the 0.5 it hides).
  AUDIT 91 (12-18, Sonnet; 9f03eccb): no finding above LOW. Fixed before round 43 ran (stopped a fourth time):
  (LOW) the work part's one bound could still cut the per-alternative baselines after a long use list: the
  diagnosis is now three parts bounded alone (bytes, uses, alternatives: 800, 700 and 700 characters, about
  2.1 KB in all, the design's earlier "2,000" corrected); (LOW) a discard on a work figure that is not finite
  now says "(not finite)", so a NaN-made discard (none is possible today: every producer is a finite sum or
  product of integers) is named for what it is; (NIT) bounded_text's comment states limit + 3.
  ROUND 43 (12-18 03:39, build 160e03a8, fb_round41_regional 12 jobs): PASSED 12/12. E17 PROVEN (every hires
  regional job ran). E18 CAUSE FOUND by the diagnosis: the two differing uses are the regional mask blur's
  separable convolutions (input [4,1,152,180] and [4,1,228,104] at 832x1216). The template's compute is
  4*152*(180-95+1)*95 against the trace's 4*152*104*77: the template convolved with a 95-tap kernel, the
  kernel of the size it was compiled at (1024x1024: latent 128, radius ceildiv(9*128,25) = 47, k = 95), on
  inputs of the evaluated size. Baselines were 0 on both sides, and the trace's variant matched the trace, so
  nothing else was involved. Root cause: the convolution use (meta_operator_plan.cpp convolution_use_of) took
  the weight's sizes and strides as constants, which is right for a parameter but not for a weight the stage
  computes. The blur's gaussian is fb::arange(2r+1) viewed [1,1,k,1] / [1,1,1,k], with r a formula of the
  latent sides (region_feather_radius). Every template of a regional stage therefore prepared a cuDNN
  convolution of the wrong geometry for any other size. R4 caught it first (the discards); a template served
  without verification would have failed at run time with "convolution geometry omitted".
  FIX (E18): the convolution use takes each operand, input and weight alike, as the trace knows it
  (layout_of: a parameter's constant layout, a computed tensor's expressions). A normalised copy is a dense
  layout in the suggested format, explained as the operator's temporary, through one helper for both
  operands. simulated_convolution passes its parameter weight's constant layout. constant_layout
  (plan_trace.cpp) is exported for this instead of writing a second copy. The same duplication search found
  layer norm explaining its gamma/beta copies with constant shapes; they now take fb::shape of the operand,
  as its input copy already did. Searched: every other constant_shape operand site is either outside a trace
  (attention's no-trace fallback) or a packed parameter (image_family conversion).
  AUDIT 92 (12-18, Sonnet; a1c44853): no finding above LOW. Parameter weights keep their constant geometry
  (no trace entry: layout_of's constant_layout); weights made inside a trace take their ruled layout (R1
  checked), now correct at other sizes; the no-trace path is unchanged; the copy's explained layout is checked
  by explain_internal (a wrong one fails the trace, never a wrong template); prepare_convolution_use reads the
  same geometry order. (LOW) No regression test covered a computed weight: plan_rules_check's safety section
  gains case (e), a convolution with a 2n + 1-tap weight made by fb::arange and fb::view, traced at 8 and at
  20, each template's answer at the other size checked by R4 against a fresh trace and its compute against
  the convolution's own, 2 x n x 8 x (2n + 1) (pre-fix, the template at 8 asked 20 convolves 60 rows with 17
  taps: 44 rows, answered and flagged by both checks; at 20 asked 8, 41 taps over 24 rows: no output, an error
  naming the constant weight). AUDIT 93 (12-18, Sonnet; ea3d6451): (HIGH) as first written the case could never
  run: real cuDNN preparation needs the daemon's carved arena (prepare_convolution throws without it), which a
  host tool beside the service must not carve; it would also have opened a CUDA context on card 0 beside
  foxburrowd. Fixed: plan_operator gains replace_operator_preparer (a registered kind's preparer swapped,
  its prepared uses forgotten, the old one returned), and the case swaps the convolution's for a stand-in that
  reads the use's geometry as prepare_convolution_use does and answers output and compute from it on the host,
  restored when the case ends. No card is touched; the tool stays host-only. The analytic compute check names
  a constant weight as the cause, apart from other failures. (plan_eval_bench registers its stand-ins for
  kinds it never installs, so it needs no swap.)
  AUDIT 94 (12-18, Sonnet; 2486a281): no finding above LOW; geometry and flag indices, the compute formula,
  the analytic value and the pre-fix failure checked. Fixed: (LOW) a preparation in flight across a swap could
  put the replaced preparer's answer into the fresh cache: each kind counts its replacements, and a
  preparation made under an earlier count is served to its caller but not kept; (LOW) the stand-in checks the
  geometry and flag sizes as prepare_convolution_use does, and refuses a transposed convolution (another output
  formula) rather than answering it wrong; (NIT) the restore cannot throw out of the destructor; (NIT) the
  other direction's pre-fix failure (a kernel larger than its input) names the constant weight; the design's
  "refused" wording corrected.
  AUDIT 95 (12-18, Sonnet; 6bccedf9): no defect above NIT; the generation logic (0 in the daemon, which never
  replaces a preparer: no behaviour change) and the arithmetic checked. (NIT) fixed: the stand-in refuses a
  zero stride or group count rather than dividing by it.
  (LOW, no change) the store's kFormat is not bumped: a variant from before the fix is never served, because
  the store is keyed by the build hash (the binary's path, size, mtime and inode, and the CUDA and cuDNN
  versions) and drops other builds' directories at start. (NIT, kept) a small Layout copy per use.

- [x] **E19** (FOUND 12-18, the settle test, passes A-C: R3's coverage that prod's own values never fill. OWNER
  12-18: "1.2s on the first few SDXL images is fine, so long as it's once per build. We usually go weeks on a
  single build on prod." "you'll only ever see 20, 30, rarely 40 and sometimes 50. If you're waiting for more,
  they will not come. Especially true for other model types who don't even allow the user to choose.")
  CAUSE: R3 asked every read symbol verified at min(8, legal) values per key before a template answered
  unverified. Prod's steps are 20/30/40/50 or fixed by the model, so a key never reaches 8 step values and
  verifies (a full trace, about 1.3 s for SDXL denoise) for the life of the build: 100 of the last 140 denoise
  plans in pass C were template+verify, and denoise_base traces stayed at 65 a pass.
  DECISION: one rule for every symbol, read or not: a value verified itself, or any value inside the verified
  range once 2 distinct values are verified (min(2, legal)). Why 2 is the sound count, not a cheaper one:
  a template's formulas are DERIVED from the trace's symbolic sizes, not fitted to samples, so more sample
  points prove nothing more about a formula (curve-fitting needs degree + 1 points; a derived expression needs
  none). What verification exists to catch is a size the trace did not record, a number frozen at its traced
  value, and every such defect found so far disagreed with the trace at the first other value: E9 and E10
  (frozen sizes, round 39), E18 (a convolution weight's taps, found at the first other size, 832x1216). A frozen
  number that grows with its size differs at a second value; one that agrees at both verified values and differs
  only between them (a saturating, piecewise or modular size: a clamp at a bound, a rounding) is narrower, and
  is what the periodic check is kept for. Kept: the range (a read the expressions missed
  is not trusted to extrapolate past every verified value: plan_rules_check safety (d), which needs it, still
  passes by construction), the division entries and loop count classes (each a handful of cases, filled in a
  few jobs), and the periodic check (every 64th use) as the long-run net for a frozen read that matters only in
  part of a range. The unread-symbol rule (E15) was already this rule; S3's key constant (one value, asked at
  it) is its first case. Effect: a key's verification ends within its first few jobs of a build (about 2 per
  key, plus the extremes), the once-per-build cost the owner set.
  FIX WRITTEN: src/plan_cache.cpp: kR3Values = 2; symbol_missing (one helper for read and unread symbols,
  the reason still naming an unread one) and r3_values_needed (shared with templated_memo_key's star rule,
  which keeps its stricter unread-only condition: a star answers every value, so it needs the count and the
  range, not one verified value). §4 R3 updated.
  AUDIT 96 (Sonnet, 55cd6ae1), every finding fixed (e9971d2c and the settle-check commit):
  - MEDIUM, the settle extrapolation (Replay::run_loop/settled/skip: the pool's rise fitted over the last periods
    and projected over the skipped passes) answers a value inside the range with no trace, its only net the
    periodic check; R4 at a verified value compares it with a trace, but not at the values between. FIXED, the
    SETTLE CHECK: PlanVariant::evaluate(..., settle = false) replays every pass (Replay::settle_ gates the skip),
    and PlanCache replays a fresh answer that skipped passes again that way before serving it, compared by
    compare_plans at R4's tolerance. Once per memo key (later uses take the memo), on a plan worker, no trace:
    the cost is one unskipped replay, the steps' own replay ops (no operator preparation: the uses were prepared
    by the first evaluation). A difference becomes the verification reason "settle check: ..." (GET /plan trace
    kind "settle check", logged at error, counted settle_checks / settle_differences on GET /plan): the full
    trace follows and its R4 discards the variant; if that trace fails, the job takes the unskipped answer, not
    the extrapolated one. Proof in plan_rules_check's step loops: every count 8-48 and 80 of every sampler, the
    unskipped replay skips nothing and equals the skipping answer exactly (and each equals a fresh trace).
    Research: the settle skip is the replay's own steady-state detection (Replay::settled: same shape and same
    rise over 3 periods, the period up to kSettlePeriods), a linear projection valid only while the pool's
    best-fit behaviour stays periodic; the check makes it verified per value rather than assumed.
  - MEDIUM, folded-middle guards dropped (in_folded_middle, plan_template.cpp:972). VERIFIED SOUND, recorded,
    no change: only a rule's PRECONDITION is dropped (GuardRecord::precondition, RuleCall::require: the operator
    throws wherever it fails, so it selects no path and a violated one fails the real job, never sizes it
    wrong); every deciding guard of a folded pass is kept. And the fold is enforced in code: decide()
    (plan_template.cpp:672-680) takes a middle only where every middle pass's encoded stream (its allocations,
    frees, operator uses and loops, encode()) equals the represented pass's; the passes plan_repeat skipped are
    pool-identical repeats of an InPlace body (plan_access.cpp:702-770: skipped only after two passes leave the
    Meta pool unchanged). The audit's "nothing enforces that every pass runs the same code" was wrong on that.
  - LOW: symbol_missing dropped the empty-set guard: FIXED (r3_symbol_missing tests seen.empty() before
    dereferencing begin/rbegin; e9971d2c). LOW: the tagger seat sweep still spread 8 values with a stale comment:
    FIXED (each key's two extremes, tagger_cache.cpp spread; e9971d2c). LOW: no test of the rule: FIXED
    (r3_symbol_missing/r3_values_needed exported in plan_cache.hpp; plan_rules_check safety (f), 9 cases read
    and unread plus the count rule). LOW: the design overstated "any second value": corrected above.
    NIT: the check order changed the reason kinds GET /plan counts: FIXED (range first, as before E19).
    NIT: E19's mark and the "8 values" history: the history lines are dated records of what was true then
    and stay; the rule's statement (§4 R3) is current.
  AUDIT 97 (Sonnet, e9971d2c + b4f34779: no CRITICAL or HIGH; the settle gate traced end to end and correct;
  the folded-middle claim judged sound), every finding fixed:
  - MEDIUM, a settle difference that R4 then passed kept the variant, so every later value of its range repeated
    the unskipped replay, a full trace and the error: FIXED. A variant whose skipping and unskipped replays
    differ is DISCARDED after the trace whatever R4 says (settle_diff joins r4_diff: "the variant's skipping and
    unskipped replays differ (settle check)"): such a template is a defect whichever replay the trace sides
    with, the key goes to the exact tier as for any R4 failure, and the discard is the one loud record.
  - MEDIUM, the unskipped replay was untimed and its cost unbounded: FIXED as measured, not capped: it is timed
    into its own per-op histogram (GET /plan ops[].settle, beside answered/preparation) so its real cost on
    prod-shaped work is read from the settle passes; a cap would serve an unchecked extrapolation, which is the
    thing the check exists to stop. Its cost is the loop's own passes replayed (no trace, no preparation).
  - LOW, after an unskipped replay that refused or threw, a failed full trace still served the extrapolated
    answer silently: FIXED (logged at error: "serving the settle extrapolation's answer unverified"; the variant
    is discarded on the trace path as above; counted settle_refusals, apart from settle_differences: the NIT).
  - LOW, the rules check proved agreement but not that a skip was being compared: FIXED (each sampler counts the
    step counts whose answer skipped passes and were compared with the unskipped replay; none fails the check).
    A forced-wrong-skip negative case is NOT added: it needs a fault switch inside Replay, a test-only path in
    production code; the check's detection is compare_plans, which safety (d) and (e) already prove catches
    a wrong answer in both directions.
  - LOW, with settle off the history was still captured every middle pass: FIXED (not captured; the list
    compaction capture's walk did is kept, compact(depth)).
  - LOW, the tagger sweep's comment kept the 8-value reasoning and spread(2,2) queued one grid twice: FIXED.
  - NIT, compare_plans's doc comment was separated from it by the R3 block: FIXED (the R3 block moved above).
  AUDIT 98 (Sonnet, 3894cdc3: no CRITICAL or HIGH; the discard path, memo, locks and compact(depth) verified),
  every finding fixed:
  - MEDIUM, an unskipped replay that THREW discarded the variant for good, against the cache's own rule (a
    variant is discarded by a comparison, never by a throw): FIXED. Only a proven disagreement discards (the two
    replays differ, or the unskipped one does not apply where the skipping one did: both deterministic). A throw
    asks for the full trace, whose R4 decides, logged at warn and counted settle_errors.
  - LOW, a proven disagreement whose full trace then failed left the variant in place: FIXED (discarded there
    too, under the entry's lock and generation check; the job takes the unskipped answer).
  - LOW, settle discards were counted under "verification": FIXED (reason kind "settle check" in
    ops[].discards, as in full_traces). LOW, R4's side-by-side replay diagnosis ran for a settle-only
    disagreement, where the two it compares agree: FIXED (skipped). LOW, two error lines for one event: FIXED
    (the discard's line is the one; it carries the difference and the passes skipped).
  - NIT, the settle time included operator preparation: FIXED (subtracted, as `answered` does; the comparison
    is outside the clock). NIT, the counters' comment: FIXED (differences and refusals discard; errors do not).
  AUDIT 99 (Sonnet, 68c48324: no CRITICAL, HIGH or MEDIUM; declarations, locks, generations, keying verified),
  every finding fixed:
  - LOW, a settle disagreement the trace also differed from was discarded as "verification": FIXED (any
    settle disagreement is named "settle check", R4's own difference appended "; and against the trace: ...").
  - LOW, where the unskipped replay did not apply AND the full trace failed, the job was served the skipping
    answer just found untrustworthy: FIXED (no answer is served: the trace's failure is the job's, as where no
    variant answers; where the unskipped replay gave an answer, that one is served). LOW, a thrown replay's
    trace was counted with the proven disagreements: FIXED (kind "settle check could not replay", apart).
  - NIT, a throw while copying the unskipped answer left both a verdict and an error: FIXED (the verdict is set
    last). NIT, AUDIT 98's "the job takes the unskipped answer": only where there is one, as above.
  AUDIT 100 (Sonnet, 0df776d6): NO findings. Build fix 1ef234eb (the unasked ops' stats row built by field
  name: the new settle field had broken its positional list; found by the compiler).
  **E19 PROVEN 12-18 06:50-07:10, glucose, build 1ef234eb (fresh build hash, every key cold), settle passes
  A, B, C (fb_settle_{a,b,c}, 66 jobs each): 198 of 198 jobs passed, 0 discards, 0 failures. Settle check:
  498 + 865 + 935 = 2,298 unskipped replays, 0 differences, 0 refusals, 0 errors (p99 per op 0.2-30 ms; SDXL
  VAE decode 5 ms, denoise_base 19 ms, the upscaler 30 ms).** sdxl/denoise_base full traces per pass: 104
  (cold), 37, 45, against 65 a pass before E19 and not falling; "R3: a loop count class" (the step count's
  value coverage, what E19 changed): 2, 0, 0; template share 29%, 56%, 55%. What still traces in pass C is not
  value count: 20 a symbol's range and 10 division entries (sizes the earlier passes had not drawn), 6 keys
  with no variant yet, 5 periodic checks, 4 no variant applies. sdxl/vae_decode: 1,525, 429, 450 traces, share
  50%, 73%, 73%. Those remaining kinds fall as a key's sizes are seen: P3's readings, on prod-shaped traffic.

- [x] **E20** (CLOSED 12-19 19:50: T1 and T2 passed in plan_rules_check, T4 and T5 on glucose 12-18 14:46-14:59, plan-missed-items lines 1838-1855; 0 h3_dit_sample discards in every P3 reading since, 13,177 stage runs on 12-19 among them. FOUND 12-18 09:21 local, P3 reading on build 1ef234eb, up since 06:50; was OPEN, cause not yet
  read) **h3/h3_dit_sample: template discarded at its ninth variant.** Log, 09:06:04, cuda:0, 576x576, job
  35597875: "template discarded, the key is served by exact traces: a ninth variant (the limit is 8): a size is
  pinned to a value"; the trace's reason "no variant applies: variant 1: guard 40 does not hold at
  foxburrowd+0x150f7af; variant 2: guard 40 does not hold at (the same site)". The key went 3 variants (07:25)
  -> 4 (07:42, guard 40) -> 5 (07:48, "loop sage3_heads_owned runs 1 passes; its bodies serve 2" and "loop
  h3_qkv_owned runs 3 passes; its bodies serve 4 or more") -> 6 (08:31, guard 40 again) -> 8 (08:57 and 09:01,
  the same two loops and "loop h3_head runs 3 passes; its bodies serve 4 or more"), then the ninth. One key
  serves the sizes 544x544, 576x576, 448x640, 512x608, 416x608, 384x640, 448x672; the SAME size (576x576)
  meets different pass counts of the owned loops on different jobs, so the split is not by picture size alone
  (text length or frame count, to be read). What is to be read before any fix: which value drives the pass
  counts of `h3_qkv_owned`, `sage3_heads_owned`, `h3_head`; why a pass count outside a variant's body classes
  makes a NEW VARIANT (the product of three loops' classes and guard 40 passes 8) where the SDXL step loop
  adds a class inside one variant ("R3: a loop count class"); what guard 40 at foxburrowd+0x150f7af compares.
  Since the discard the key is served by exact traces (196-473 ms each, 6 in 7 minutes). The job ran. Fix owed
  with the next build; the 06:50 window is void for h3_dit_sample as for rrdb.
  - **CAUSE (read 12-18; the full reading with file:line, the live store's guards and the research is in the
    to-do plan, "DESIGN 2.2d (E20)").** No size was pinned: the limit's message guessed wrong. Every split was a
    real one, by values of the request, and they multiply. (1) The pass counts of the row and head chunk loops
    (`h3_qkv_owned`, `h3_out_owned`, `h3_rows`, `h3_head`: ceil(rows / 8192); `sage3_heads_owned`: 56 heads over
    a chunk that follows the sequence length) lie at 1 to 6, inside the counts the compiler made exact (a
    middle was served from head + tail + 2 passes up, and four of the loops made their output in pass 0, a
    head pass). (2) Alignment pads that allocated only when the rows were not a multiple: the int8 GEMM's 32
    rows (guard 40, `int8_convrot.cu`), the FP4 path's 128 tokens, Sage3's key-mean rescale. (3) fb::matmul's
    size-1 broadcast test on a head chunk of one head. Up to 768 combinations for the one key.
  - **FIX WRITTEN 12-18 (engine 70342bd0 sources, 86ec7e02 compiler, 440ad838 tests; not yet built).**
    Sources: a pad that only aligns never decides (the int8 rows are padded where they are quantised, the
    NVFP4 block scales are made at whole tiles, the FP4 zeroing and the key-mean rescale are unconditional,
    `pad128` is one allocation); Sage3's head loops multiply by one bmm with no size-1 test; every chunk
    loop's output is made before its loop (H3 rows, qkv, out, head; LTX feed-forward tokens; LTX VAE tiles);
    the H3 head always runs in slices. Compiler: see §5.2a's amendment below. Limit: 8 stays, and its message
    lists what each variant was made for. Awaiting the audit, the build and tests T1-T6 of the to-do plan.
- **P3 READING 12-18 09:21 local (build 1ef234eb, 06:50-09:19, prod-shaped traffic on glucose):** settle
  checks 3,677, differences 0, refusals 0, errors 0. Traces 6,774; evaluations 13,812; keys 1,514; variants
  2,074. Discards: rrdb 2 (the 08:21 event on both cards; root cause and fix in the to-do plan, 2.2c) and
  h3_dit_sample 1 (E20). No other op has a discard. Template answers against full traces, by op: vae_decode
  6,574 answered (R3 range 1,646, division 308, loop class 232, no variant applies 278); vae_encode 1,177;
  denoise_base 168 (no variant applies 64); denoise_hires 22 against 94 "no variant yet"; text_encode 32
  against 122 "no variant yet" and 30 periodic checks; moss_dit_sample 76 (no variant yet 86, range 68);
  moss_vae_decode 84 (no variant yet 106); ltx_vae_decode 102 (no variant applies 54); tagger 5,040 answered
  on 8 traces. Items 3, 4, 5, 8, 9, 11, 12 stay open: two ops discarded in the window, and "no variant yet"
  still leads on the SDXL hires and MOSS ops, so traces have not settled.
- **P3 CLOSING READING 12-18 14:20 local (build 1ef234eb, 06:50-14:20; the window's last, the next build
  replaces it):** settle checks 14,058, differences 0, refusals 0, errors 0. Traces 15,432; evaluations
  32,549. DISCARDS 8, on four ops, each a defect already found whose fix is written and waits for the build:
  "a ninth variant" on h3_dit_sample 1, ltx_dit_sample 1 (14:13, 1176x776x73), ltx_vae_decode 2 (14:06,
  1312x1568x121, both cards): E20; "verification" on rrdb 4: S9 (to-do plan 2.2c). No other op discarded.
  Answered against full traces: sdxl vae_decode 19,640 / 8,494, vae_encode 4,420 / 2,073, denoise_base
  287 / 660, denoise_hires 84 / 338, text_encode 143 / 461; moss_dit_sample 247 / 398, moss_vae_decode
  243 / 477, moss_text_encode 250 / 410, moss_init_latent 234 / 348; ltx_vae_decode 448 / 704,
  ltx_text_encode 177 / 33, ltx_connect 176 / 32; h3_text_encode 153 / 61, h3_dit_sample 67 / 158; tagger
  5,040 / 8; rrdb 185 / 154. NOT CLOSED: items 3, 4, 5, 8, 9, 11, 12 stay open (four ops discarded; full
  traces still outnumber answers on the SDXL denoise and text ops and on every MOSS op). The window starts
  again on the build that carries E20, S9 and the plan store (2.3: variants then survive restarts, which is
  what lets traces settle across builds' restarts of one build).
- **P3 READING 12-18 15:13 local (THE NEW WINDOW: build 15be21de from 14:33, f16cfbb2 = 68a7783f from 14:45;
  restarts of that binary at 15:00 and 15:12 for the store's tests):** DISCARDS 0 on every op, in the log
  and in GET /plan, across prod traffic and four targeted job sets (round42 h3classes, ltxpads, rrdb_t0,
  rrdb_t2: 14 of 14 jobs ok). Settle checks 147 at 14:59 (differences 0, refusals 0, errors 0) and 286 by
  15:10 after a restart. The four ops that discarded on 1ef234eb: h3_dit_sample holds 2 variants over the
  six E20 cases (8 or more before); ltx_dit_sample traced only at new keys or with a named refusal;
  ltx_vae_decode refused by guards only; rrdb `template+verify variant=1/1` at every size after a dtype's
  first. The plan store carried 493 keys / 592 variants across the 15:00 restart (same directory; 39
  `template` and 15 `template+verify` answers of the first 80 plan lines after it). NOT CLOSED: forty
  minutes and three restarts are no window; items 3, 4, 5, 8, 9, 11, 12 stay open until hours of prod
  traffic on this build show 0 discards and full traces falling per hour.

**P3 READING 12-18 17:13 (glucose on e9408eff, up since 16:33; the window restarts with it, and the plan
store is new with the build, so the first hour traces afresh).** 0 template discards, 0 plan errors or
warnings; `/api/v1/plan`: settle_checks 394, differences 0, refusals 0, errors 0, failures 0; keys 746,
variants 888, traces 2069, evaluations 6809, memo hits 29447. Traces per ten minutes falling as coverage
fills: 229, 547, 123, 26, 12 (templates 282, 752, 170, 91, 50). Trace reasons: 773 "no variant yet" (new
store), the rest "no variant applies" by tile-loop passes (98), a guard (38), an operator's workspace count
(18): all served by a further variant, none a discard. The one discard of the earlier window (birefnet,
15:53) is fixed and proven (plan-missed-items 2.3). No item closed: this build has 40 minutes; items 3, 4, 5,
8, 9, 11, 12 close after hours of 0 discards with the trace rate settled.

**P3 READING 12-18 19:13 (glucose restarted 18:59 on the third build of plan item 2.4; the window and the
plan store restart with it: 14 minutes).** 0 template discards on all 27 ops, 0 `[plan]` discard lines, 0
`[error]` lines; `/api/v1/plan`: settle_checks 124, differences 0, refusals 0, errors 0, failures 0; keys
918, variants 1068, traces 1757, evaluations 5865, memo hits 6660. Per op (keys / traces / template answer
share): sdxl vae_decode 257 / 660 / 0.90, vae_encode 84 / 236 / 0.83, denoise_base 24 / 86 / 0.54,
denoise_hires 14 / 34 / 0.40, text_encode 22 / 22 / exact; upscale rrdb 76 / 202 / 1.00; tagger 4 / 11 /
1.00 (5040 answers); ltx vae_decode 24 / 56 / 0.25, dit_sample 6 / 14 / 0.38; h3 dit_sample 3 / 6 / 0.33.
Every R3 trace was served by a further variant (a symbol's range, a division entry, a loop count class).
One known defect, not a discard: `h3_dit_sample` forecast 2 misses of 12 (the planned output's storage
bytes rounded to the alignment; fix written in eefdefb3, in the fourth build now compiling).
TO READ in step 9 of item 2.4 (key fragmentation): MOSS ops answered no template in this window and made
one key per trace (`moss_vae_decode` 192 keys, `moss_hires_encode` 80, `moss_init_latent` 38,
`anima_vae_decode` 23). No item closed: the window is 14 minutes and is about to restart with the fourth
build.

**P3 READING 12-18 21:13 (glucose restarted 20:00:34 on 97314714, the build that closes plan item 2.4; the
window and the plan store restart with it: 73 minutes).** 0 template discards on all 29 ops, 0 `[plan]`
discard or warning lines, 0 `[error]` lines; `/api/v1/plan`: settle_checks 830, differences 0, refusals 0,
errors 0, failures 0; 0 forecast misses, 0 failed ahead builds, 0 failed probes; keys 1211, variants 1598,
traces 3616, evaluations 8186, memo hits 32137. Log trace lines per ten minutes, falling as coverage fills:
551, 618, 132, 71, 94, 118, 34 (the first two include item 2.4's test sets and their coverage probes).
Template answer share per op (keys / traces): sdxl vae_decode 0.90 (445 / 1435), vae_encode 0.85 (84 /
363), denoise_base 0.46 (64 / 178), denoise_hires 0.40; moss_dit_sample 0.90, moss_vae_decode 0.91 (146 /
299), moss_init_latent, moss_text_encode, moss_hires_encode 1.00; anima_vae_decode 0.96 (117 / 295),
anima_dit_sample 1.00; h3 every op 1.00; ltx_dit_sample 0.85, ltx_vae_decode 0.44 (40 / 170), the other
ltx ops 1.00; upscale rrdb 1.00; tagger 1.00 (5040 answers). MOSS and Anima now answer from templates (the
19:13 window showed none: too few jobs then, and their coverage probes did not exist yet). Every R3 trace
was served by a further variant. No item closed: the window is 73 minutes; items 3, 4, 5, 8, 9, 11, 12
close after hours of 0 discards with the trace rate settled, and no further restart is planned for 2.4.

**P3 READING 12-18 23:20 (glucose restarted 23:13:42 on be899dfa, the twelfth build of plan item 2.5c
tonight; the window and the plan store restart with each: 7 minutes).** 0 template discards on all 15 ops
seen, 0 `[plan]` discard lines since the 21:13 reading; `/api/v1/plan`: settle_checks 88, differences 0,
refusals 0, errors 0, failures 0; 0 forecast misses; keys 269, variants 288, traces 413, evaluations 5262,
memo hits 4383. Too short a window for a rate: every trace is a first one ("no variant yet") or an R3 trace
served by a further variant (sdxl vae_decode 175 first + 96 R3 over 174 keys, answer share 0.42; denoise_base
0.40; tagger 1.00, 5040 answers). No item closed: items 3, 4, 5, 8, 9, 11, 12 close after hours of 0
discards with the trace rate settled, and 2.5c's builds restart the window each time; the window that can
close them starts when 2.5c's last build is up.

**P3 READING 12-19 01:14 (glucose restarted 01:04:23 on build 76 of the readiness work, Tier 3 stage 2;
the window and the plan store restart with each: 10 minutes).** 0 `[plan]` discard lines since the start;
`/api/v1/plan`: settle_checks 256, differences 0, refusals 0, errors 0, failures 0; keys 420, variants 483,
traces 868, evaluations 6158, memo hits 5345. Coverage probes: moss_dit_sample 138 traced of 138,
moss_init_latent and moss_text_encode 254 traced + 2 covered of 256, sdxl_denoise_base 66 traced, 50
dropped; anima_text_encode 3 `bindings_differ` (a probe sent for a shape whose bindings on that job it
already held: it covers nothing and is refused by design, plan_cache.cpp; not a settle refusal, not a
discard). Too short a window for a rate, and build 77 (audit 25's fixes) restarts it again. No item closed:
items 3, 4, 5, 8, 9, 11, 12 close after hours of 0 discards with the trace rate settled, which needs a
glucose that stays up; that window starts when Tier 3 stage 2's last build is up.

**P3 READING 12-19 05:55 (glucose up since 04:51:32, the window an hour old):** 0 `[plan]` discard lines;
`/api/v1/plan` at 11:49Z: settle_checks 421, differences 0, refusals 0, errors 0, failures 0; traces 2,310;
every forecast op 0 misses (sdxl_vae_decode_final 111 checks, sdxl_denoise_base 66, h3_dit_sample 28, the LTX
ops 3 each). No item closed: the 5.5 build restarts glucose next, and the window with it.

**P3 READING 12-19 07:13 (glucose up since 06:03 on the 5.5 build, 0a78d8d5; window 70 minutes, with the 5.5
fence tests T1-T10 and the canonical testset (started 07:0x, running) in it).** 0 `[plan]` discard lines and 0
`[plan]` warning or error lines since 06:03 (the 32 discard lines in the log's tail are all of 12-18's builds,
before items E15-E20 closed). `/api/v1/plan` at 13:13Z: settle_checks 1232, differences 0, refusals 0, errors 0,
failures 0; forecasts 652 checks, 0 misses; keys 1074, variants 1442, traces 3746, evaluations 9007, memo hits
57463; 0 discards on all 28 ops. Full traces per ten minutes (snapshots): 187, 539, 698, 969, 421, 108, 253; the
peaks are T1-T10 and the testset's first shapes, the trough (108) is the quiet 06:50-07:00 interval. Template
answer share per op (answered / answered + traces): tagger 1.00 (5040), moss_init_latent 0.92, moss_dit_sample
0.86, moss_text_encode 0.86, ltx_connect 0.74, ltx_text_encode 0.70, moss_vae_decode 0.63, anima_dit_sample
0.61, sdxl vae_decode 0.52 (526 keys), rrdb 0.46, vae_encode 0.42, denoise_base 0.41, ltx_image_encode 0.38,
h3 ops 0.00-0.29, ltx_dit_sample 0.20, sdxl text_encode 0.19 (exact by design: 48 keys, 15 periodic checks),
denoise_hires 0.14, ltx_vae_decode 0.13 (68 "no variant applies" over 48 keys: LTX decode shapes are each new
in the testset's video lines), anima_vae_decode 0.00 (73 keys, each its first trace). Every R3 trace was served
by a further variant. No item closed: items 3, 4, 5, 8, 9, 11, 12 need hours of 0 discards with the trace rate
settled on serving traffic; this window is 70 minutes and test-driven. Next reading after the testset ends.

**READINESS 2026-12-17 18:31:** glucose runs build 43 (e3550705, every code commit; workers.enabled = 0, not
serving prod: the owner re-enables it). Rounds 30-36 passed (0 errors, 0 discards); audits 51-64 fixed in full;
plan_rules_check passes (rules, expressions, 8 safety checks, step loops at every count 8-48 and 80). Open, and
closed only outside this session's hands: P3 items 2-5 and 8-12 (prediction and R3 cost on real traffic: GET /plan
snapshots, logs/plan_snapshots/10.0.2.50.jsonl, once glucose serves prod, the fleet after the owner's rollout),
item 6 (the embedder, served only by burrows not yet on this build).

- **P3 READING 12-19 07:30 local (glucose daemon up since 06:04 local; window 14:19-15:29Z, 70 minutes of
  prod-shaped traffic, MOSS-heavy):** settle checks 14,847, differences 0, refusals 0, errors 0; discards 0 on
  every op; plan failures 0. Full traces per hour (first hour -> last 10 minutes, scaled) and template answer
  share: moss_dit_sample 431 -> 383/h at 89%; moss_text_encode 237 -> 156/h at 84-88%; moss_init_latent 194 -> 132/h
  at 92-96%; moss_hires_encode 120 -> 982/h at 79-82% (new sizes: "R3: a symbol's range" 84, "no variant yet" 80);
  moss_vae_decode 811 -> 982/h at 72% -> 44% (616 keys, new sizes); sdxl vae_decode 961 -> 36/h at 61%
  (periodic checks 670 of the first hour); sdxl denoise_base 101 -> 24/h at 40%; rrdb 161 -> 407/h at 50-57%;
  ltx_text_encode 2/h at 93-100%, ltx_connect 1/h at 96-100%. Verdict: no defect (0 discards, 0 differences,
  0 refusals). Items 3, 4, 5, 8, 9, 11, 12 stay OPEN: 70 minutes is not a settled window (the MOSS ops' traces
  are still driven by new sizes, R3 coverage filling), and this daemon is replaced by the 9.1 build now compiling
  (plan-missed-items 9.1), which opens the next window.

- **GAP IN THE P3 READING, found 12-19 (plan-missed-items 9.1, T2): it read discards and settle results only.**
  A stage that outgrows its plan logs `[execution-overdraft] ... finished N byte(s) over plan` and is admitted
  on the card's spare room: a wrong answer the reading never saw. The reading (`p3read.py`, scratch) now also
  takes the daemon's log files and prints overdrafts per op (stages over plan of stages planned, median and max
  over). Every overdraft is a defect, as a discard is. Tabulated by boot over 12-17 13:32 to 12-19 10:00 (glucose):
  h3_text_encode (E22), moss_text_encode (E21), h3_dit_sample (1-16 MiB, 1-4 stages a boot on 12-17/18 builds;
  none on the 12-19 builds: re-read in the next window before it is closed as fixed).
- [x] **E21** (FOUND 12-19; CLOSED 12-19 19:40 by the P3 reading: 0 overdrafts in 13,177 stage runs on the 4x build) **moss_text_encode: the first run per card after a boot carves one 48 MiB
  workspace block more than its plan** (plan 274,726,912, peak 322,909,696; every later run fits at 272,913,408).
  Reading so far is in plan-missed-items 9.1's T2 findings: every large span is a W4A8 weight expanded to int8
  and its transposed copy; the extra block is the MLP's second projection's transposed copy, so a freed 48 MiB
  block was taken or held between its free and that request on the first run only. The planner's
  `PoolSimulation` and the arena's pool are both best fit, no split. fe0dee3d's trace names the cause
  (`[pool-reuse]` for a smaller request taking a traced-size block, and every fitting block's state at a growth).
  - **CAUSE (read 12-19 10:56, f5c43eb3, the first run after the boot):** small requests take large freed blocks.
    `[pool-reuse] asked=368640 block=50331648` (a 360 KiB tensor in a freed 48 MiB block), `asked=1572864
    block=33554432`, `asked=122880 block=33554432`. The next 48 MiB request then finds every 48 MiB block
    `live` (the new growth record: `fitting: 50331648:live 50331648:live`) and grows the pool. Both pools'
    best fit has no upper bound: a request takes the smallest freed block that holds it, whatever its size.
    So which block a tiny tensor lands in depends on what happens to be free at that moment. Any allocation
    present in one run and not the other (a first-use one here) moves a large block, and the plan, built
    from a different run, carves one block fewer. The defect is the unbounded reuse rule. The first-run
    allocation only exposes it.
  - **RESEARCH.** PyTorch's caching allocator (c10/cuda/CUDACachingAllocator.cpp, 2.6) separates small
    (<= 1 MiB, packed in 2 MiB buffers) and large requests into two pools (`get_pool`). It does not let a
    block it will not split serve a request much smaller than itself. `get_free_block`: "Do not return an
    oversized block for a large request" and "Allow oversized block size to be rounded up but within a
    limit" (`max_non_split_rounding_size`); the design comment: "oversize cached blocks will still satisfy
    requests within 1MB of the oversize cached block size". Our pools never split, so every block is in
    PyTorch's oversize case, and ours alone had no bound. Size-class allocators bound the same waste by a
    ratio (buddy systems at most 2x, Knuth TAOCP vol. 1 §2.5; jemalloc's classes at most 1.25x).
  - **DESIGN (decided).** One rule, `pool_block_serves(block, asked)` in `pool_simulation.hpp`: a freed block
    serves a request only when it is at most a fixed ratio of the request (first set at 2x; **SUPERSEDED by
    the measured 4x below, "RATIO MEASURED": `block <= kPoolReuseRatio * asked`**). The arena's pool
    loop stops at the first cached size past the bound (the index is ascending). `PoolSimulation::allocate`
    treats such a block as no fit. The plan and the run then make the same choice by construction, and an
    allocation one side has and the other lacks costs its own size, never a large block. A ratio, not an
    additive margin as in PyTorch: our sizes scale with the job (tokens, pixels), and a fixed margin would
    reject reuse between a layer's passes at large sizes and allow 100x waste at small ones. The first
    reasoning for 2x (it keeps the logged reuse within one family, 16 MiB in a 32 MiB block, and refuses
    every theft read, 21x to 136x) is replaced by the measurement below. Effects at 4x: a reused block
    wastes at most three quarters of itself (it was unbounded), and some plans grow where they had counted
    a theft as reuse. Training's segment replays and the prewarm use the same pool model, so they stay
    exact; a much smaller shape (beyond 4x) no longer lives in a larger shape's blocks.
  - **IMPLEMENTED 6538adc3; audit fixes in the next commit.** The audit found the arena testing the rule on
    the raw request where the Meta allocator asks the 512-aligned size: a 100-byte tensor would refuse the
    512-byte block the plan reused (any request just past a 512 multiple likewise). The arena now tests
    `align_up(bytes)`. The growth record lists every block that holds the request, a refused one as
    `too-large`, so a growth the rule causes stays visible. Stale index entries past the bound are left for
    a later request of their size; each is re-validated on use (harmless). Open for the test round: the
    template's periodic-settle detection (kSettlePeriods = 4) was tuned under the unbounded rule; a loop
    that no longer settles costs planning time, never a wrong answer. Read the SDXL/H3 loops' settle lines
    and the planned pools (`[execution-fit] planned=`) against today's for growth.
  - **RESULT ON GLUCOSE (build 6538adc3..ce4574ec, 12-19 11:37):** the MOSS first run after the boot
    (diag_moss_text.ini) fits its plan, and 0 overdrafts on any stage over it, 8 MOSS sizes and an H3 long
    prompt. The bound's cost against the 11:26 boot, like for like: MOSS VAE decode peak 666 -> 773 MiB
    (cuda:1), H3 DiT 1,690 -> 2,034 MiB; text encoders fell (H3 868 -> 388, MOSS 262 -> 176 planned).
  - **RATIO MEASURED (12-19 12:10), replacing the reasoned 2x.** plan_trace_dir on for one boot; one new-size
    job each of SDXL, Anima, MOSS, H3, LTX (fb_ratio.jsonl). The structure traces (`a<asked>/<charged>`,
    `f<n>`, `E <peak> <pool>` a trace) were replayed offline at each bound (scratch ratio_replay.py:
    best fit, no split, a trace's own allocations). The 2x replay equals the daemon's own pool on all 195
    traces (0 mismatches), so the table is exact for these sequences. MiB, each op's largest trace pool:

    | op | live peak | 1.25x | 1.5x | 2x | 3x | 4x | 8x | unbounded |
    |---|---|---|---|---|---|---|---|---|
    | anima_vae_decode | 2151 | 7065 | 6969 | 6050 | 5115 | 5113 | 4859 | 4605 |
    | sdxl_vae_decode_final | 4314 | 7469 | 7468 | 6467 | 6407 | 6406 | 6398 | 6398 |
    | sdxl_vae_encode_hires | 2619 | 5499 | 5499 | 4213 | 4212 | 3537 | 3440 | 3290 |
    | ltx_vae_decode | 1059 | 2054 | 1392 | 1496 | 1331 | 1470 | 1405 | 1387 |
    | sdxl_denoise_hires | 738 | 1691 | 1364 | 1065 | 1041 | 1102 | 1065 | 1052 |
    | sdxl_esrgan | 620 | 1118 | 1070 | 1050 | 1041 | 1050 | 1050 | 1050 |
    | h3_vae_decode | 418 | 787 | 762 | 705 | 693 | 692 | 670 | 721 |
    | sdxl_denoise_base | 180 | 513 | 414 | 331 | 277 | 271 | 268 | 263 |
    | ltx_dit_sample | 225 | 433 | 433 | 323 | 322 | 323 | 331 | 359 |
    | anima_dit_sample | 203 | 350 | 350 | 315 | 284 | 294 | 279 | 286 |
    | ltx_text_encode | 191 | 320 | 320 | 252 | 244 | 229 | 252 | 253 |
    | ltx_connect | 124 | 224 | 212 | 176 | 176 | 170 | 168 | 168 |
    | **total** (with sdxl_text_encode, 5-9, and anima_text_encode, 0-1, not listed) | | 27532 | 26261 | 22451 | 21149 | 20663 | 20191 | 19839 |

    **DECISION: 4x** (`kPoolReuseRatio`, pool_simulation.hpp). 4% over unbounded in total (2x: 13%, 8x: 2%).
    Every theft read in E21 (21x to 136x) is still refused. What a mismatch between plan and run can cost is
    bounded by four times the allocation that differs; at 8x it would be eight times, for 2% less memory.
    A tighter bound is not better: below 2x the pools grow fast (1.5x: 32%, 1.25x: 39% over unbounded). Not monotone per
    op (LTX VAE decode is smallest at 3x, H3 VAE decode at 8x): no single ratio is best for
    every op. 4x is within 11% of each op's best: anima_vae_decode 11% (5,113 against 4,605 unbounded),
    ltx_vae_decode 10%, sdxl_vae_encode_hires 8%, the rest 6% or less. The H3/MOSS DiT and text traces were not taken (stored
    templates answered them); their 2x readings above stand until the P3 window on the 4x build.
  - **4x ON GLUCOSE (build e7c66a3c, boot 12-19 11:55, a fresh plan store: every stage a first run).** MOSS
    first run (diag_moss_text.ini), 8 MOSS sizes, H3 long prompt: all pass, **0 overdrafts**. Planned
    workspace MiB, mean per op (unbounded 11:26 boot / 2x 11:36 / 4x 11:55):

    | op | unbounded | 2x | 4x |
    |---|---|---|---|
    | h3_dit_sample | 1822 | 2166 | 1914 |
    | h3_text_encode | 868 | 388 | 384 |
    | h3_vae_decode | 722 | 706 | 694 |
    | h3_audio_decode | 196 | 218 | 196 |
    | moss_vae_decode cuda:0 | 390 | - | 412 |
    | moss_dit_sample | 850 | 855 | 857-864 |
    | moss_text_encode | 262 | 176 | 176 |

    H3 total (the four stages): 3,608 unbounded, 3,478 at 2x, 3,188 at 4x. **E21 CLOSED** on these runs;
    the P3 readings on this build are the proof over hours of traffic (any overdraft reopens it, and E22 is
    read in the same windows).
  - **E23 (NEW, 12-19): a never-split pool is well over its live peak, whatever the bound.** Unbounded, the
    pools above are 1.26x (sdxl_vae_encode_hires, 3,290 against 2,619) to 2.14x (anima_vae_decode, 4,605
    against 2,151) their ops' live peak, 1.5x in total (19,832 against 12,842); at 4x, up to 2.4x (anima
    5,113). (The commit e7c66a3c's subject says 2-3x: wrong, this is the reading.) The waste is the never-split, never-coalesce block pool itself: a block made for one
    tensor size serves only sizes near it. The plan system knows each stage's whole allocation sequence
    before it runs (the template replays it), which is exactly what static memory planning needs: assign
    each tensor an offset in one region so that tensors alive at once do not overlap. Research: TFLite's
    greedy-by-size offset assignment, and Pisarchyk & Lee, "Efficient Memory Management for Deep Neural Net
    Inference" (arXiv:2001.03288, 2020), reach within a few percent of the live peak on real networks;
    XLA's buffer assignment and TVM's static planner do the same for compiled graphs. Here that would make
    a stage's workspace close to its live peak (about 2,200 MiB for anima_vae_decode instead of 5,113; about
    12,842 MiB in total for this set, the sum of the live peaks, instead of 20,657) and make plan == run hold by construction (the run takes the plan's offsets, not a best fit).
    The open questions before a design: tensors the run makes that the trace did not (the first-run
    allocations E21 met: a fallback region, or a refusal that names them), library workspaces sized at run
    time, and loop bodies the template extrapolates (offsets must repeat a period). Recorded as the next
    item after the P3 readings; it is a change of the arena's pool, not of the plan's model.
  - **RESEARCH 12-19 20:00 (E23's design pass; sources in Sources).** Assigning each traced tensor an offset in one
    region, given its lifetime, is the dynamic storage allocation problem (rectangle packing: lifetime on one axis,
    bytes on the other), NP-hard in general, with good approximations and fast heuristics:
    - Greedy by size (TFLite; Pisarchyk & Lee, arXiv:2001.03288): sort by size, place each at the lowest offset
      that fits beside the already placed tensors alive at once. Within a few percent of the live peak on CNNs.
    - TelaMalloc (Google, Pixel 6 TPU, 2022): search with constraint pruning, for on-chip memory where a
      failure to fit is fatal.
    - MiniMalloc (ACM ASPLOS 2023): exact-or-near, orders of magnitude faster than TelaMalloc on the same
      benchmarks; offsets are the only variables, lifetimes fixed.
    - idealloc ("Futureproof Static Memory Planning", arXiv:2504.04874, 2025): a (2+epsilon)-approximation
      built for about a million buffers, first against four production allocators on hard instances; a DATE 2026
      paper reports it fitting more often than MiniMalloc.
    - The University of Chicago thesis "Memory Planning for Deep Neural Networks" (arXiv:2203.00448) compares the
      greedy families (by size, by breadth) on real networks.
    For E23 the instances are small (a stage's trace: hundreds to tens of thousands of allocations) and the plan
    is computed once per variant and stored, so an exact or near-exact packer (MiniMalloc's style) is affordable
    at trace time; the run then takes the stored offsets. The open questions recorded above (allocations the
    run makes that the trace did not, library workspaces sized at run time, loop bodies the template
    extrapolates) are what the design must answer before code.
  - **CODE READ 12-19 20:10 (what E23 changes; the design follows from these).**
    - The plan side: `PoolSimulation` (`pool_simulation.hpp`) is THE allocation model of the Meta trace
      (MetaAllocationTraceScope), ResourceLiveness and the template evaluator. It records sizes only (slots as
      runs of equal sizes), no offsets and no lifetimes. The template evaluator does not replay every pass of a
      loop: `extrapolate` adds a growing body's slots and `apply_transition` applies a recorded pass's free list.
      So an offset plan must be PERIODIC across a loop's passes (a pass's offsets the same, or shifted by a fixed
      stride), or the evaluator must learn offsets per pass; a flat per-trace packing alone does not serve a
      template.
    - The run side: the arena's private pools (`cuda_arena.hpp:1690-1709`, `PrivatePool`, `PoolBlock`,
      `pool_blocks_`, the index of cached blocks by size) do best fit with no split under `pool_block_serves`.
      E23 replaces that, for a stage that has an offset plan, with one region of the plan's size and the plan's
      offsets handed out in allocation order (the allocation's sequence number in the stage), checked against the
      plan's size at each request.
    - Therefore the design has three parts, decided in this order: (1) the offset model in the trace (each
      allocation's size, birth and death in the stage's sequence, and its loop pass); (2) the packer (greedy by
      size first; an exact pass only where it pays, measured on the 195 traces E21 kept); (3) the run's mismatch
      rule (an allocation the plan did not have, or of another size: the fallback region of item E21's analysis,
      bounded and counted, never a silent overdraft).
  - **MEASURED 12-19 20:50: greedy offsets on the E21 traces, every op** (`tools/testset/plan_paths/offset_pack.py`:
    the structure traces E21 replayed, uncaptured traces (pool 0, the weights' own) left out as E21's replay does;
    each op's largest trace; greedy by size, ties by birth, each at the lowest offset clear of every allocation
    alive at the same time; placed allocations indexed by time buckets). The 4x pool total equals E21's measured
    20,663 MiB, so the replay is the daemon's. MiB:

    | op | allocations | live peak | 4x pool (today) | greedy offsets |
    |---|---|---|---|---|
    | sdxl_vae_decode_final | 238 | 3697 | 6406 | 3697 |
    | anima_vae_decode | 311 | 1965 | 5113 | 1965 |
    | sdxl_vae_encode_hires | 394 | 2616 | 3537 | 2617 |
    | ltx_vae_decode | 208 | 835 | 1470 | 835 |
    | sdxl_denoise_hires | 28606 | 665 | 1102 | 689 |
    | sdxl_esrgan | 986 | 620 | 1050 | 620 |
    | h3_vae_decode | 45350 | 342 | 692 | 349 |
    | ltx_dit_sample | 167176 | 181 | 323 | 201 |
    | anima_dit_sample | 30755 | 202 | 294 | 216 |
    | sdxl_denoise_base | 51933 | 167 | 271 | 173 |
    | ltx_text_encode | 6954 | 164 | 229 | 170 |
    | ltx_connect | 412 | 112 | 170 | 112 |
    | sdxl_text_encode | 1832 | 2 | 5 | 3 |
    | **total** | | **11569** | **20663** | **11648** |

    Greedy offsets are 0.7% over the live peak in total (0% on the VAE stages, 1-11% on the loop stages), where
    the never-split pool is 79% over. E23 is worth its cost: -44% of every stage's workspace on these traces, and
    the plan equal to the run by construction. (An earlier run of this script, without the birth tie-break and
    without dropping the uncaptured traces, read 0-17% over: the tie-break matters, the order of equal sizes.)
  - **DESIGN DECISIONS (12-19 21:00), from the measurement and the code read:**
    1. The packer is greedy by size with ties by birth (measured above). No exact packer: it is within 0.7%.
    2. Offsets are a property of an EXACT allocation sequence. A template answer for new bindings replays a
       different sequence (other sizes, other pass counts), and packing it per answer breaks the evaluation's 2 ms
       bar on a 50,000-allocation loop. So offsets are computed per loop STRUCTURE, not per sequence: a loop pass's
       allocations that live and die inside the pass are packed once for the pass (its offsets relative to the
       pass's base, the same every pass, since the passes of a body are alike); allocations that cross passes
       (carried state) and the head and tail are packed around them. The template then evaluates a pool size as
       head + max(pass) + tail with the cross-pass terms, in O(1) per loop as today's extrapolation does.
    3. The run takes the stage's offset plan: one mapped region of the plan's size; each allocation gets the
       offset of its sequence number in the stage (its pass and its index in the pass for a loop). An allocation
       the plan did not have (a different size at that number, or one more than planned) is served from a
       fallback span outside the region, counted and logged, never an overdraft of the plan and never a silent
       one (the reuse bound of E21 stays as the fallback's rule).
    4. Order of work: (a) the offset model on exact traces first (sequence numbers, the packer in C++, the run
       side, the fallback), proven on the VAE stages, which are not loops and are where most of the saving is
       (3,697 vs 6,406; 1,965 vs 5,113); (b) loops after, on the periodic model of decision 2.
    5. **Stream safety (found reading the run side, 12-19 21:10).** Today's pool reuses a freed block only once the
       streams that used it are done (`PoolBlock::ready`, `stream_uses_`, the block's stream; cuda_arena.cpp near
       3108). Static offsets reuse ADDRESS RANGES, not blocks: an allocation placed over a range a freed tensor
       held must not be handed out while a kernel on another stream may still read that tensor. The offset plan
       therefore keeps today's rule at range granularity: each planned range records the stream and completion
       event of its last occupant; an allocation whose range overlaps one not yet complete for its own stream
       waits on that event (cudaStreamWaitEvent: no host block, the order the GPU already needs) when the occupant
       was another stream, and needs nothing on the same stream (stream order is the guarantee, as today). This is
       what CUDA graphs' own memory planning does for captured graphs (nodes' memory reused only along
       dependencies). Never a silent reuse: a range whose occupant's event cannot be recorded goes to the fallback.
    6. Where the plan's sequence and the run's part (decision 3's mismatch), the rest of the stage takes the
       fallback, counted per op (GET /plan `offsets_fallback`), so a family whose runs drift is seen at once.
    Open before code: where the run numbers a stage's workspace allocations (the arena's execution pool sees every
    allocation of the stage's owner; the Meta trace numbers them in the same order only if both count the same
    allocations: the trace's uncaptured ones, weights and outputs, are outside the pool on both sides).
  - **STEP (a) BUILT 12-19 (7a1c9fe4, audit fixes 02e450ac..ddf6af92): the run's own trace.** With `plan_trace_dir`
    set, each execution pool writes its allocations and frees in the plan trace's format at retirement
    (`<owner>.cuda<N>.run.trace`, appended, one header a retirement); `tools/testset/plan_paths/plan_vs_run.py`
    compares it with the same stage's plan trace. **FIRST READING (glucose, prod traffic, 12-19 20:5x):**
    - Non-loop stages: the run's sequence is the plan's, nearly. moss_text_encode 99.8-99.9% of the run's
      allocations in common (longest common subsequence) over 10 runs: 4,903 planned against 4,905-4,910 run, the
      differences 2-9 small allocations (512 B to 16 KiB) the run makes and the trace does not, and two equal sizes
      in swapped order (1,290,240 and 1,536 at #2-#3). moss_init_latent: equal (1 allocation, 8 runs).
    - Loop stages: not comparable by trace. moss_dit_sample's plan trace has 8,700-10,400 allocations against
      57,000-71,000 in the run (the template extrapolates the denoise passes; 13-16% in common): decision 2's
      periodic model is required for them, as designed.
    - Most stages had no plan trace at all: a stored template answered them. So the offsets cannot come from the
      trace alone: the template evaluator's replayed sequence (which it walks to answer) is the source, and it
      must give the same sequence the trace gives.
    **CONSEQUENCES FOR THE DESIGN (replacing decision 6):** (i) the run matches allocations to the plan by size in
    order with resynchronisation: an allocation equal to the next planned size takes that planned offset; one that
    is not (a run-only allocation) is served from the fallback span and the matching continues with the next; a
    planned allocation the run never makes leaves its range unused. Measured above, this keeps 99.8%+ of a
    non-loop stage's allocations at their planned offsets; (ii) the fallback span must hold the run-only small
    allocations: sized by measurement (their sum per op, from these run traces), not a guess; (iii) two equal-size
    allocations in swapped order match each other harmlessly (same size, same lifetime class), but two of
    different sizes in swapped order break the match for one: counted per op (GET /plan) so a family whose order
    drifts is seen.
  - **SECOND READING (12-19 21:2x, 46d98f13, SDXL jobs of prod and of the test bot; the run's resynchronising rule,
    `tools/testset/plan_paths/plan_vs_run_resync.py`: an allocation equal to the next planned size, or one up to 64
    ahead, takes it; else it is run-only):**

    | op | runs | run allocations at their planned place | run-only |
    |---|---|---|---|
    | sdxl_vae_decode_final | 6 | 100% (plan 238 / run 199; plan 1190 / run 998) | 0 |
    | sdxl_vae_encode | 1 | 100% (plan 180 / run 148) | 0 |
    | sdxl_text_encode | 13 | 100% (1,824 to 29,136 allocations) | 0 |
    | sdxl_esrgan | 3 | 99.2% (plan 986 / run 640) | 5, 56-75 MB in all |
    | moss_text_encode | 10 | 99.8-99.9% | 2-9, 512 B to 16 KiB |

    So for every non-loop stage measured, the plan's sequence holds the run's in order; the plan has allocations
    the run does not make (238 vs 199: they leave unused ranges, never a shortfall). TO READ before the fallback is
    sized: ESRGAN's five run-only allocations are large (11-15 MB each): a library workspace the run sizes at run
    time (cuDNN's), which the plan does not trace; the design must either trace it (the operator's prepared
    workspace, plan_operator.hpp's `funding`) or keep it out of the offset region. ALSO: sdxl_text_encode's 29,136
    allocations are a loop over layers (the template extrapolates it too), so the per-pass model of decision 2 is
    needed for the text encoders as well as the denoise loops.
  - **READ 12-19 22:3x: ESRGAN's run-only allocations are NOT a library workspace.** Matched per position
    (`esr_extra.py` over the three sdxl_esrgan runs, against each run's best plan block): two input-sized at #3-#4
    (6,291,456 = 3x1024x1024 fp16: the upload's divide and clamp) and three after the plan's last allocation
    (25,165,824 twice = the bicubic and the x255 round at the 2048x2048 target, 12,582,912 = its uint8). They are
    the stage's own pre- and post-conversion in `SDXLPipeline::generate_hires_pre`, which the plan does not trace:
    `upscaler_resource_plans` traces the RRDB forward only and each caller adds a HAND FORMULA for its conversions
    (`SdxlEsrganStage::resource_plans` input_copy + workspace_reuse; `device_image_upscale_plans` input*3 +
    resized*3 for Anima and MOSS; `UpscaleStage::resource_plans` in job.cpp, output + output/4). So the plan's
    sequence lacks them and the formula's bytes are a sum, not a layout. The same read found the four run bodies
    duplicated: `AnimaPipeline::stage_esrgan_upscale` and `MossPipeline::stage_esrgan_upscale` are the same code;
    `generate_hires_pre` repeats `sdxl_hires_encode_pixels`' upload and `sdxl_vae_decode_pixels`' x255 round;
    `run_upscale` repeats the round; `esrgan_tiled_upscale` takes `keep` and `budget` and reads neither (and
    `sdxl_esrgan_upscale` computes both only to pass them).
  - **DECISION 7 (12-19 22:4x): the plan traces a stage's whole device work; no hand formula beside a trace.**
    Static planners plan the whole computation's buffers, never a sub-graph plus an estimate (XLA's buffer
    assignment over the whole HLO module; TFLite's arena over every tensor of the subgraph; Pisarchyk & Lee plan
    every intermediate): an allocation outside the planned sequence cannot have an offset, and a formula's sum
    cannot say where its tensors live or when they die. The upscale family gets ONE body,
    `upscale_picture` (esrgan_common): the input conversion by encoding (host uint8 HWC; [0,1] float; [-1,1]
    float), the RRDB forward with its clamp and non-finite check, the resize to the target when it differs, and
    the output conversion by encoding (uint8; [-1,1] float). The run calls it with the net; `upscaler_resource_plans`
    traces the same function on meta tensors, keyed by the encodings, the input's dtype, whether it resizes, and
    the target's sides as symbols. The four hand formulas are deleted; the four run bodies call the one function;
    the shared conversions (`host_rgb_to_unit`, `unit_to_bytes`) are the ones the VAE paths use too; the dead
    `keep`/`budget` parameters go. Every other stage measured (VAE, text encoders) already traces its whole work
    (0 run-only allocations in the second reading); the remaining hand terms in plans are the generic input
    copies (`stage_resource_plan.cpp`, the framework's transfer of a stage's inputs, outside the stage's code)
    and the tagger's input copies, read next.
  - E23 work, in order:
    - [x] ~~7a `upscale_picture`: one body for the four upscale stages, traced whole; the hand formulas deleted.~~
      d08fc15b (written; built with the next round). Also, by the duplication rule: `pixel_encoding` holds THE
      picture conversions, now used by the SDXL decode and hires encode, the four finalize stages (Anima, MOSS,
      Z-Image, Flux2: their pack plan is one float copy, its bytes exact, where it was 1 or 3; Z-Image's pixels
      may move one level on an exact .5 tie, clamp-then-scale against its old scale-then-clamp, the same
      conversion the others ship), the Anima trainer preview's hand copy of it, birefnet and hydra35; host
      pictures upload as bytes and convert on the card (a third of the PCIe bytes). jtp3's x255 conversion
      truncates where the others round (the reference's preprocessing): left as it is, not the same conversion.
      AUDIT of d08fc15b (12-19): no plan/run mismatch in any of the four stages; fixed: the trainer preview's
      hand copy, run_upscale's device/dtype check before the upscaler is loaded, [[noreturn]], includes. Read, no
      change: vae_decode_x_final's new size check cannot reject a trainer sample (samples are on the 64 grid,
      train_dataset.cpp), so it only catches a defect it used to hide.
    - [x] ~~7b the tagger's and the generic input copies.~~ READ 12-19 23:1x: both are uploads of a stage's inputs
      at two known points (`copy_stage_tensor`, reached from `take_or_cached` inside the run; the tagger's
      `tagger_kind.cpp:67-69`), and the plan already budgets them apart from the workspace (`input_copy_bytes`,
      per input, aligned). DECISION: they stay outside the offset region; step 9 serves them from the plan's
      input-copy span, marked at those two points by a scope the arena reads, so they neither enter the region
      nor count as run-only. The finalize stages' pack plan (`image_pack_resource_plan`) is computed, not
      traced: its sequence is two allocations (the clamped copy, the bytes), declared with it for step 8.
    - **DESIGN 8-10 (12-19 23:3x; code read: plan_template.hpp's Program, plan_access.cpp's plan_repeat).**
      The offsets are computed on the PROGRAM a variant compiles, not on a trace: the program already holds
      what an offset model needs, per body its allocations and frees in order (ProgramOp), each free's
      allocation located by a ProgramRef (the same pass, k passes back, a pass from the start or the end), and
      per loop its head bodies, one middle body, its tail bodies and `kept` (middle allocations never freed in
      the loop). An evaluation already evaluates each site's bytes; the offsets follow from those numbers and
      the structure, in time linear in the program (never in the passes):
      - A body without loops: greedy by size, ties by birth (decision 1), over its allocations' lifetimes in
        the body's order.
      - A loop is one block in its parent body, alive from its first pass's first allocation to its last
        pass's last free; inside it, the middle body is packed ONCE and its offsets serve every middle pass,
        by the lifetime class of each allocation: (a) freed in the same pass: packed into the pass's
        region; (b) freed k passes later (carried state): k + 1 copies used in rotation, copy p mod (k + 1) in
        pass p -- modulo variable expansion (Lam, PLDI 1988), the software form of the rotating register
        file of the polycyclic machine and Rau's modulo scheduling: a value alive across k iterations needs
        k + 1 distinct homes, no more; (c) kept (never freed in the loop): a span of count x size after the
        rotation, pass p's at base + p x size (the evaluator's `extrapolate` is this growth). Head and tail
        passes are bodies of their own, packed as straight line around the middle's block.
      - Nesting: a loop inside a middle body is a block of that body, packed the same way, recursively.
      This hierarchy costs some of flat greedy's sharing across a loop's edge; measured before it is kept
      (step 11 compares it with offset_pack.py's flat greedy on the same traces).
      - Run side (9): `fb::plan_repeat` runs in the run as a plain loop; it tells the arena's stage cursor
        where a loop begins, where each pass ends and where the loop ends (a thread-local hook, read only
        when the stage has an offset plan), so the run walks the same program: within a body an allocation
        equal in size to the next planned one, or one within a short window ahead, takes it (the
        resynchronising rule measured at 99.2-100%); any other is run-only and goes to the fallback span; a
        free returns its range to the stream-event rule of decision 5.
      Sources: Lam, "Software Pipelining: An Effective Scheduling Technique for VLIW Machines", PLDI 1988
      (modulo variable expansion); Rau, "Iterative Modulo Scheduling", MICRO 1994 (doi 10.1145/192724.192731);
      Relax (arXiv:2311.02103) for symbolic-size planning; the 2023 MLSys "Safe Optimized Static Memory
      Allocation for Parallel Deep Learning" for fixed offsets with concurrency (no-overlap constraints only
      where streams can race, decision 5's rule).
    - **ALGORITHM 8 (12-19 23:5x), from the Replay's code read (plan_template.cpp Replay: run_body, free,
      resolve, step; refs' levels index the enclosing loops outermost first; `shared` levels are the loops whose
      pass the free shares, Same or Rel k).** A separate pass over the Program (Replay's skipping and
      transition reuse stay as they are), given the evaluation's site bytes and loop counts:
      1. Each allocation INSTANCE gets a HOME: for its free's ref with c = shared, (i) all shared levels Same:
         home is the body at depth c holding both (the item lives inside one pass of loops 1..c); (ii) the
         last shared level Rel k: home is loop c's block, CARRIED k (k + 1 rotating copies, modulo variable
         expansion); (iii) never freed: home is the root, alive to the stage's end. Levels below c (the
         allocation deeper than its home) multiply the item: FromStart/FromEnd one instance, a Range its
         passes (lo .. n-1-k2), a Rel/Same below can not occur by construction.
         A site freed by several refs (the last pass's instance escapes, the others are carried) has one home
         per instance class; the class of an instance is decided by its passes (FromStart k: pass k; FromEnd
         k: pass n-1-k; Range: lo..n-1-k2; otherwise the in-loop rule), the same test at the run.
      2. A body's items: its home allocations, alive from the op that makes them (or the child loop op that
         holds the making) to the op that frees them (or the child loop op that holds the freeing), times
         their multiplicity; and each child loop's BLOCK, alive during that loop op. Packed greedy by size,
         ties by birth (decision 1). Its region = the packing's extent.
      3. A loop's block = max over its pass bodies (head, middle, tail) of their regions + its rotation area
         (each carried site: (k + 1) x bytes x multiplicity, for the middle body's sites; one copy for a head
         or tail site, alive the whole loop). Recursion from the innermost loops out; the root's region is
         the stage's offset region, the plan's workspace when offsets are used.
      4. The run asks offset(site, the open loops' passes): the enclosing blocks' bases (each loop block's
         base in its home body's packing) + the item's offset + instance index x bytes (multiplicity) or
         (pass mod (k + 1)) x bytes (rotation).
      5. Proof, not trust: a checker replays the whole flattened program (every pass, settle off) and fails
         the variant's offsets if two live instances' ranges overlap or one passes the region: run with the
         settle check (E19's place), so every offset plan the run takes has been checked once for its key.
    - [ ] 8 the offset plan in C++: sequence numbers, greedy by size with ties by birth, stored per variant.
      WRITTEN 2af1ac16 (12-20 00:2x), as a MEASUREMENT first: `plan_offsets` (ALGORITHM 8) on the evaluation's
      numbers, `OffsetChecker` on the every-pass replay the plan cache now runs for every fresh answer (the
      settle check's replay, also for answers that skipped nothing); GET /plan per op `offsets` {checks, errors,
      mean_region_mib, mean_pool_mib, mean_peak_mib, mean_ms} and `offset_checks` / `offset_errors`. The run does not take the offsets
      until 0 errors and the region against the pool are read on glucose's traffic (closes 8; then 9).
      AUDIT of 2af1ac16 (12-20), all fixed before any build: (HIGH) a site in a loop below the rotating loop's
      middle body got 1 copy (its own body is not the middle: the test is now the site's ancestor at that depth);
      (HIGH) the rotating classes of one site shared one area while each numbers its instances from its own range
      (two classes alive in one pass both took index 0): one area per class now; (MEDIUM) the check replayed every
      pass on every fresh answer, on the answering path: now once per variant (claim_offset_check) plus the
      settle checks, which replay every pass anyway; (MEDIUM) a vector made per checked allocation and a sorted
      vector's inserts: one reused buffer, a map; (LOW) checks counted with nothing checked, a silent refusal,
      sums where means are read: counted only when instances were placed or a defect found, the refusal said,
      GET /plan gives means and the measurement's own ms; (LOW) the packing scanned every placed item: indexed by
      time buckets; (LOW) the program's invariants are checked (throws), not indexed past. BEFORE STEP 9 the
      offsets the run takes must be checked for the bindings it runs (per memo key, as the settle check is), not
      once a variant. SECOND AUDIT (b0b51773), fixed: the bucketed packing met a long-lived item once per shared
      bucket (a pair is now met in the bucket of the later birth only); mean_ms divided a non-settle sum by every
      check (every check timed now); the once-a-variant claim was spent by a check whose replay threw or did not
      apply (given back once; a variant with nothing to check keeps it); a rotation's copies are at most its
      class's passes. No overlap path was found. THIRD AUDIT (41d68732, 8b4f2602), fixed: a failure that repeats
      was paid on every answer (given back once only, counted as `failed`, said at each doubling); the timing
      held the settle comparison (the replay alone now); a settle check now takes the claim (its replay is the
      variant's check).
      **READING 1 (12-19 23:1x, glucose on e6b32079, minutes of prod + the targeted upscale set):** 217 checks,
      0 overlaps, 0 failed; settle 197/0/0/0. Region against the never-split pool, mean MiB: moss_vae_decode 824
      vs 1308 (-37%), moss_dit_sample_hires 6009 vs 7995 (-25%), moss_dit_sample 827 vs 1114 (-26%),
      moss_text_encode 104 vs 175, sdxl vae_encode 727 vs 873 (-17%), sdxl vae_decode 708 vs 793 (-11%),
      tagger 454 vs 516; but anima_vae_decode 406 vs 393 and anima_dit_sample 306 vs 294 (+3-4%). The "peak"
      read then was the simulation's, which counts CHARGED blocks (a reused block's whole size), so regions below
      it were no defect; the checker now records the true live peak (bytes asked) and every check logs one
      `[plan-offsets]` line with the layout (largest loop blocks: block, largest pass body, rotation; the
      never-freed bytes), to find where the hierarchy loses to flat greedy (0.7% over the live peak in
      offset_pack.py) before step 9.
      **READING 2 (12-19 23:2x, glucose on 6ff6fe7d, the true live peak; E26 confirmed: two LTX ancestral jobs
      passed, 0 `[plan]` errors, failures 0):** 173 checks, 0 overlaps. Region over the TRUE live peak, summed
      over the checks' lines: tagger 0% (no loop), moss_text_encode +5%, sdxl vae_encode +12%, moss_dit_sample
      and _hires +24%, sdxl vae_decode +44%, anima_vae_decode +94% (worst line 2.06x). Many lines are exact
      (sdxl vae_decode 90.2 / 90.2; anima 33.2 / 33.1); the overhead is ROTATION: the worst anima line's loop
      block is 4,893 MiB = pass bodies 1,733 + rotation 3,160, lines at 1.8-2.0x likewise (rotation 88-176 MiB
      beside bodies of 49-97). The rotation areas are laid AFTER the pass bodies' region, so a carried value,
      alive only from its making in pass p to its free in pass p + k, can never share the space the pass body's
      items leave free outside that span.
    - **DECISION 10a (12-19 23:3x): the middle body and its carried values are packed together on a cyclic
      timeline.** The register-allocation literature for software-pipelined loops does exactly this: lifetimes
      across successive iterations are cyclic intervals (Hendren, Gao, Altman, Mukerji, "A Register Allocation
      Framework Based on Hierarchical Cyclic Interval Graphs", CC 1992; Mukerji's thesis, McGill 1994), with the
      kernel unrolled by the modulo-variable-expansion factor u (Lam 1988). Here: u = the largest k + 1 among
      the loop's middle-to-middle carried classes; the window is u copies of the middle body (T = u x its op
      count); each body item and child loop block occupies its span in every copy at ONE offset (the same every
      pass, so nested loops and body rules are unchanged); each carried class's copy c is an arc from its making
      in copy c to its free in copy c + k, modulo T, with its own offset (OffsetRule::copy_offset). All are packed
      greedy by size, ties by birth, against every item whose spans meet theirs. Carried classes made or freed
      outside the middle body (a head or tail site, a free in a tail pass) keep the separate area. Measured
      against reading 2 before it is kept.
      **READING 3 (12-19 23:4x, glucose on 2972cdfc, decision 10a; the targeted sets passed, 8/8 and 2/2):** 226
      checks, 0 overlaps, settle 208/0/0/0. moss_vae_decode now +0.2% over the true peak (1108 vs 1106 MiB, pool
      1701), but the worst lines are unchanged: anima_vae_decode 2.06x and sdxl vae_decode 1.57x are EXACT loops
      (no middle: every pass its own head body; the worst anima line has 311 instances, one loop, block 4,893 =
      bodies 1,733 + rotation 3,160): a value carried from pass p to p + 1 is a head site's class, laid in the
      rotation area alive the whole loop. The window only serves a middle body.
    - **DECISION 10b: an exact loop is packed on a linear timeline.** Its passes run its bodies in order, each
      once, so pass p's body is segment p of one timeline; every body item and child block keeps its span
      shifted into its segment, a carried class (one pass's site) is the straight span from its making in
      segment q to its free in segment q + k, and all are packed together (the loop's block is that packing's
      extent, no rotation area). This is decision 1's greedy over the loop's own flat order, which offset_pack.py
      measured within 0.7% of the live peak.
      **READING 4 (12-19 23:3x, glucose on 0e408430, decision 10b; upscale set 8/8; LTX set 2/2 jobs ok but one
      tripwire, E27):** 214 checks, 0 overlaps, settle 197/0/0/0, 0 `[plan]` errors. Region over the TRUE live
      peak: sdxl vae_decode +0.6% (was +44%), sdxl vae_encode +0.2% (was +12%), moss_vae_decode +0.2%,
      moss_hires_encode 0.0%, moss_text_encode +0.6%, moss_init_latent 0.0%; moss_dit_sample +42.5% (worst
      1.45, 123 checks of prod traffic: its middle loops' carried classes made in head passes or freed in tail
      passes keep rotation areas: next). Against the never-split pool: -21.1% in total (sdxl vae_decode -40%,
      moss_text_encode -43%, moss_hires_encode -37%, moss_vae_decode -30%, sdxl vae_encode -25%, moss_dit_sample
      -16%).
    - **DECISION 10c (12-20 15:3x): a loop with a middle is packed on ONE axis: its head passes, a peeled
      prologue and epilogue of middle passes, the steady middle folded into the cyclic window, its tail
      passes.** READING 4's last overhead (moss_dit_sample +42.5%) is the rotation area `pack_loop` lays after
      the largest pass body for every carried class that is not middle-to-middle (made in a head pass, or freed
      in a tail pass): alive the whole loop, sharing nothing. Software pipelining meets the same edges: the
      kernel (the steady state, modulo variable expansion over u copies) runs between a PROLOGUE and an
      EPILOGUE of partial iterations generated explicitly, so the kernel's register rotation holds only in the
      steady state and values entering or leaving it are allocated in the edge code (Rau, Schlansker,
      Tirumalai, "Code Generation Schema for Modulo Scheduled Loops", MICRO-25 1992, pp. 158-169; Lam 1988;
      Hendren et al. CC 1992 for the cyclic interval graph of the kernel). The layout:
      - Every pass p maps to a SLOT of the axis: a head or tail pass its own slot (its body once); the first E
        middle passes (prologue) and the last X (epilogue) their own slots; the steady middle passes between them
        to window slot (p - head) mod u. E = the furthest middle pass a head-made class reaches (its free's pass
        - head + 1), X = the furthest back a tail-freed class is made (n - tail - its pass); both bounded by the
        largest k, so the axis is linear in the program (never in the passes). With no steady pass left (m <= E
        + X, m the middle count) every middle pass is its own slot: the loop is laid exactly (decision 10b is
        this case with no middle, the same code).
      - Each body's items and child blocks are ONE item with a span in every slot of that body (the same offset
        every pass: the middle's rules and nested blocks are unchanged).
      - Each carried class is laid by its INSTANCES' images: an instance made in pass a and freed in pass a + k
        covers the rest of a's slot, the whole slots of the passes between, and the start of a + k's slot up to
        its free. A middle-to-middle class keeps u copies ((pass - head) mod u, its copy_offset); every other
        class is one pass's site (a head body or the pass k before a tail body: asserted, as the exact loop's
        classes are) and gets one item. Steady instances are represented, not enumerated: an image depends only
        on the instance's phase when both ends are steady, so the first u steady instances of a class plus the
        last k (whose free leaves the steady part) cover every one; full steady passes inside an image collapse
        after u (they cover the whole window). The folding is conservative (a slot unions the passes it stands
        for), never optimistic: two instances alive at once in the run always meet on the axis.
      - All items are packed greedy by size, ties by birth (decision 1); the loop's block is the extent. No
        rotation area remains; the window of decision 10a is the steady part of this axis, and pack_exact_loop and
        the window code become this one function (the duplication rule).
      - Proof: the OffsetChecker's every-pass replay (ALGORITHM 8 step 5) checks every variant as before; the
        measurement is the region over the true live peak per op, against READING 4.
      WRITTEN b4d41937 (12-20 15:4x): `pack_loop` is the one axis builder (pack_exact_loop, the Window and the
      rotation area removed; `[plan-offsets]` lines now list each loop's block and slots); audit running; built
      with E28, E29 (1) and E30 for glucose, then measured against READING 4.
      AUDIT 1 (b4d41937): no critical or high; the representative-instance argument, the image's steady
      collapse, slot_of over every loop shape (n < head, n < head + tail, no middle, no steady part) and the
      non-window assertions read sound. Fixed in d6bfe0b1/1aad5a13: (MEDIUM) a slots x bodies scan per loop (each
      body's slots listed once); (LOW) pack's bucket width in 32 bits could wrap near the axis guard (64 bits);
      an item's birth is its earliest span (tie order only); comments; a dead ternary. Kept, with the reason: no
      cap on u, since u, E and X are bounded by the program's own carry distances (a reference's k is a constant of
      the program), so the axis is linear in the program. AUDIT 2 (d6bfe0b1): LOW only, fixed in 2ab1d90a (an
      item's birth computed once before pack's sort, not per comparison; bodies gathered in their first slot's
      order); AUDIT 3 (2ab1d90a): clean.
      BUILT 12-20 15:30 (70a2c86c, carrying E28, E29 (1), E30); glucose restarted 15:31. GET /plan carries
      E28's per-op `outcomes` {job, probe} and `probes` (read at 15:3x).
      **READING 5 (12-20 15:4x, glucose on 70a2c86c, decision 10c; E30's LTX set 9/9 ok, 0 `[plan]` lines):** 413
      offset checks, 0 errors; settle 403/0/0/0. moss_dit_sample +43.9% over the true live peak (952 vs 662 MiB,
      400 checks): 10c changed nothing here. The layout lines say where: region 1836.5, live peak 1273.3, loop 2's
      block 1265.1 (slots 4) -- the block alone is the stage's live peak, so the 571 MiB the root adds beside it are
      root items the root sees alive across the WHOLE loop op (made before it and freed in an early pass, or made in
      a late pass and freed after), dead in the run when the loop peaks. It is 10c's edge loss one level up: a
      loop is opaque to its parent body.
    - **DECISION 10d (12-20 15:5x): one axis for the whole stage, packed once.** The hierarchy (a loop one block
      in its parent) was chosen to keep offsets periodic (decision 2), but periodicity needs only that an item has
      ONE offset in every pass, not that a loop's items share a block: an item can carry a span in every place its
      body is laid. So the stage is laid as one axis: the root body's ops in order, each loop op expanded into its
      slots (10c: head, prologue, folded window, epilogue, tail), each slot its body laid the same way,
      recursively; every item (a home class, a carried copy) gets its IMAGE on that axis -- the positions of every
      time it is alive, from its earliest making to its latest free, through partial and whole slots, steady
      passes collapsing after u as in 10c -- and all items are packed once, greedy by size, ties by birth. This is
      decision 1's flat greedy (offset_pack.py: 0.7% over the live peak) on the folded program; it keeps the
      evaluation linear in the program (the axis is the program times the slots of the loops above each body),
      and every loop's offset is 0 (the per-loop block offsets go: items' offsets are absolute in the region).
      Times: an item homed in body H made by a site below H is born at the first pass of each level of its class
      and freed at the last pass that runs its free's body at each level (conservative: the class's instances
      are alive between); a carried copy's instance from its making pass's inner first time to its free pass's
      inner last time. Measured against READING 5 before it is kept; the OffsetChecker proves each variant.
      WRITTEN 9e406cb3 (12-20 16:xx): `lay`/`lay_loop` build the axis (a loop's Geometry is 10c's), `image_body`/
      `image_loop` give each time interval's positions, `place` packs every home class and carried copy once; the
      per-loop blocks, `loop_offset` and the gather/pack_body/pack_loop code are gone; `[plan-offsets]` lines list
      the axis and each loop's slots and placements. AUDIT 1 (9e406cb3): no critical or high; the images, the
      steady collapse, slot order, first_making/last_free and the recursion's references read sound. Fixed in
      6f743d24: an item's spans sorted and merged before packing and meet() a merge walk (spans x spans per pair
      before); a laid home with no image throws (it took offset 0 silently); complete_rules' pass product checked.
      Kept, with the reason: no cap on the axis below the uint32 guard, since every slot is a pass the every-pass
      replay runs anyway (the axis is at most the replay's own length), so its cost is bounded by work the check
      already does. Built and glucose restarted 15:49. AUDIT 2 (6f743d24): LOW only; fixed in c3c50cda (a
      carried class of a laid loop with no instance imaged throws, as a home does; next build).
      **READING 6 (12-20 16:2x, glucose on 6f743d24, 10d, 35 min of prod traffic and probes):** 4,670 offset
      checks, 0 errors, 0 failed; settle 4,637/0/0/0; 0 `[plan]` warning or error lines. Region over the TRUE live
      peak: moss_dit_sample +10.5% (779 vs 705 MiB, 4,041 checks; READING 5 +43.9%), moss_vae_decode +0.2%,
      moss_text_encode +0.5%, moss_init_latent, sdxl vae_decode, vae_encode and the tagger 0.0%. Against the
      never-split pool: moss_dit_sample -42%, moss_vae_decode -35%, moss_text_encode -38%, vae_decode -38%,
      vae_encode -24%. Decision 10d is kept. Mean check time (the every-pass replay with the layout, on the plan
      workers, never on the answering path): vae_decode 106 ms, the rest 0.03-16 ms. moss_dit_sample's remaining
      10.5% is the folding's conservativeness (a window slot unions its passes) and greedy's own loss; read next
      from its `[plan-offsets]` lines before step 9.
    - [ ] 9 the run side: one region per stage, the resynchronising match, the fallback span, range events.
      **DESIGN 9 (12-20 17:4x; code read: cuda_arena.cpp's execution pool path 3124-3238 -- an owner's pool made at
      its first Transient/Workspace allocation under a StageResourcePlanScope with workspace_reuse_bytes, best fit
      with `pool_block_serves`, blocks reused on their stream or once ready; stage_resource_plan.hpp's
      StageResourcePlan; plan_access.cpp's plan_repeat, ProgramLoop's `name`; plan_template.cpp 2408-2430 where
      offset plans are made for checks):**
      - 9a HAND-OFF. A stage's answer carries its capturing simulation's offsets: `StageResourcePlan::offsets`
        (shared, const) = the OffsetPlan for the answer's numbers plus the RUN PROGRAM the cursor walks (per body
        the simulation's Alloc ops with their site and aligned bytes, and the Loop ops with their loop's name and
        geometry, copied from the variant's Program; per memo key, so the bindings are the job's own). Before a key's
        offsets are handed out they are checked for THAT key (the OffsetChecker's every-pass replay, as a settle
        check is; the requirement recorded in 8's first audit): a key whose check fails runs on the pool, logged
        at error and counted (GET /plan `offsets.refused`), a defect read like a discard.
      - 9b THE CURSOR. The run walks the same program: a thread-local stage cursor (set by the arena where the
        execution pool is chosen, read only when the stage has offsets) holds a stack of (body, op position, the
        open loops' passes). `plan_repeat` / `plan_chunks` tell it: loop begin (its name; it must be the next Loop
        op of the current body, else the cursor is LOST), pass p begin (the body loop_body_for(p) gives), loop end.
        An allocation of aligned size B takes the first Alloc op of the simulation at or after the cursor, within
        64 of the simulation's allocations in the current body (the resynchronising window measured at 99.2-100%,
        12-19, in allocations; 9.6 (c7'): other simulations' ops and loops passed), whose site's
        bytes are B; ops skipped are planned instances the run never made (their ranges stay unused). The scan
        stops at a Loop op (a loop the run has not entered owns what is after it). No match: the allocation is
        run-only (9e). A lost cursor serves the rest of the stage from the pool, logged and counted.
      - 9c THE REGION. At the stage's first pool allocation with offsets: one workspace span of `region` bytes in
        the execution pool's ownership (Lifetime::Workspace, the owner's claim: the same funding as the pool's
        blocks); a matched allocation is the sub-span at OffsetPlan::offset(site, passes); its free returns the
        range (no driver call). The region retires with the pool (retire_execution_pool), under the pool's own
        stream-completion rules.
      - 9d STREAMS (decision 5). A range freed by its own stream needs nothing (stream order). A sub-span used by
        another stream (record_stream, the arena's stream_uses_) records an event on each such stream at its free;
        an allocation whose range overlaps a range with pending events makes its stream wait on them
        (cudaStreamWaitEvent, no host block) and the record is dropped once the events have fired. An event that
        can not be recorded sends that range out of use for the rest of the stage (never a silent reuse).
      - 9e RUN-ONLY ALLOCATIONS go to the pool path as today (best fit, the reuse bound), counted per op: GET /plan
        `offsets.run` {stages, matched, run_only, run_only_peak_bytes, lost, refused}.
      - 9f ADMISSION in two steps, each measured: (A) the run takes the offsets while the plan's workspace stays
        the pool's (workspace_reuse_bytes from the Pool atom): plan == run by construction is proven on glucose
        and run_only_peak_bytes is measured per op; (B) then workspace_reuse_bytes = region + the op's measured
        run-only bound (a new atom, AtomKind::Region, beside Pool), and workspace_prewarm is not used for a
        stage with offsets (the region is one span). (B) is where the -24..-42% of READING 6 reaches admission.
      - 9g READ 12-20 17:5x: a captured forward (LTX's ltx-dit-cuda-graph alternative, cuda_graph_session.cpp's
        graph_pool_handle) allocates with the graph's own pool id, so it never reaches the execution pool (the path
        runs only for pool_id == {}): offsets serve the stage's eager allocations, and the captured ones are the
        graph's storage as today (graph_storage_bytes). The traced program holds the forward's allocations, which a
        graph replay does not make in the pool: the window skips them as planned-but-unmade. plan_chunks and
        plan_tiles both run through plan_repeat, so plan_repeat is the cursor's one hook; at run time every pass
        runs (pass skipping is a Meta-trace rule only).
      - 9a's MEMORY (found 12-20 18:0x writing 9.2): the memo holds 4,096 answers (GET /plan memo_entries at its
        bound) and an OffsetPlan is O(sites) (moss_dit_sample: 10,501 instances), so offsets kept with every memo
        answer could reach GBs. The two choices: (i) made per key at answer time and kept with the memo (memory),
        or (ii) made when the stage starts from the answer's variant and numbers (time on the stage's path), the
        check (the proof) done once per key and remembered as a proven key. The figures that decide it are
        measured first: `mean_plan_ms` (plan_offsets alone) and `mean_rules` per op (1f084526), and moss_dit's
        `multiplied_mib` for its remaining 10.5% (0922076a); built with c3c50cda.
      **READING 7 (12-20 18:2x, glucose on 0f..1f084526, 12,012 offset checks, 0 errors; settle 11,964/0/0/0):**
        plan_offsets' own time (mean_plan_ms) against the check's replay (mean_ms) and the plan's rules (mean_rules):
        moss_dit_sample 7.1 / 8.6 ms, 5,364 rules (now +7.8% over the live peak); moss_vae_decode 4.5 / 10.2 ms,
        1,533; moss_text_encode 6.2 / 7.3 ms, 4,903; vae_decode 1.3 / 44 ms, 346; vae_encode 1.1 / 7.2 ms, 266;
        h3_dit_sample 60 / 73 ms, 13,868; h3_text_encode 78 / 81 ms, 4,871; denoise_base 500 / 510 ms (one
        simulation of 3,360 items nearly all alive at once, region 9,806 MiB: pack sorted every placed item for
        each item, n^2 log n). moss_dit_sample's `multiplied_mib` is 0: its remaining overhead is the folding and
        greedy's own, not multiplied classes. FIXED (this reading): pack walks the placed items in offset order when
        sorting the met ones would cost more (b log b > placed), the same gap (the walk and the sort meet the same
        intervals in offset order; ties do not change it: `at` only grows).
        **DECISION 9a (12-20 18:3x): offsets are made when the stage starts, not kept with the memo.** A plan of
        1,000-14,000 rules (each a pass vector and its offsets) kept with 4,096 memo answers is gigabytes of host
        memory the plan system has no use for between runs; made from the answer's variant and numbers it costs
        plan_offsets' time (moss 4-7 ms, the rest to be re-read after the pack fix) once per stage RUN, in a
        stage of seconds. The proof (the every-pass check) is done once per memo key and remembered (a proven
        key: a small set beside the memo); a key not yet proven checks first, then runs. The answer keeps what makes
        the offsets (its variant, the bindings, the card): StageResourcePlan::offsets becomes a maker, materialised
        at the execution pool's creation (9c) on the stage's thread.
      **READING 8 (12-20 20:2x, glucose on f58354d6; GET /plan): the pack fix did not reach 9a's figures.**
        denoise_base mean_plan_ms 358 (1 check), h3_vae_decode 223 (62,052 rules), h3_dit_sample 64, ltx_text_encode
        43, the rest under 8. 9a puts this on every stage start, so it is measured offline first: plan_eval_bench
        `--offsets` (f9bf375f) plans and checks each capturing simulation of a stored key, as a daemon check does, and
        prints plan_offsets' own time. Reproduced: denoise_base sim 0 (3,360 items, one span each, nearly all alive at
        once) 300 ms; an H3 decode's sim 1 (62,288 items, 239,136 spans, its homes imaged in 8 placements) 720 ms;
        perf: pack 49-65% of the whole run. Causes, each measured: (1) the 256 time buckets visited an item once per
        bucket its life covered (x256 for a whole-stage item) and tested every pair a bucket held (a bucket of the H3
        axis is 2,000 positions); (2) a segment tree's range visit (tried, 510e859f) reported a meeting item once per
        canonical node: 109M reports for 1.2M meetings, 2.4 s; (3) linked entries and the scattered Item cost two
        cache misses per report (58 ns); (4) zero-byte items (1,165 of 62,288, E30's kept workspaces) sort last and
        meet nearly every placed item: 34M of the 38M reports, for an offset nothing reads (the checker returns
        before testing a zero-byte instance). FIXED 5dae4988: the meeting query is exact and flat -- a placed span
        meets a query span when it contains the query's start or starts inside it, never both (the interval tree's
        decomposition: de Berg, Cheong, van Kreveld, Overmars, Computational Geometry 3rd ed. 2008, 10.1 and 10.3),
        the stabbing half an iterative segment tree over cut indices (each containing span met once on the leaf's
        way up), the starts per cut with a bitset scanned a word at a time; cut indices from one array over the axis
        (no sort); CSR lists sized by a counting pass (every span is known before packing); meeting marks a bitset
        (L1), offsets and sizes dense; zero-byte items not packed (offset 0); the walk's order a sorted array merged
        lazily; passes_running made once per loop (a loop with no middle cost its count per ask). On frozen copies
        of three store keys the regions are byte-identical to the old pack and the checker passes every layout:
        H3 decode 717 -> 151 ms, another H3 key 179 -> 56 ms, SDXL denoise sim 0 304 -> 28 ms, sim 1 10.5 -> 7.6 ms.
        What is left is spread (meeting 38 ms, sorts 19, the index 15, the walk of the program 23, frees 20 on the
        H3 decode): constant factors, no term above linear in the reports.
        **9a REFINED (12-20 21:xx): an SDXL denoise stage pays 36 ms at every start (its two simulations), about 1% of
        an SDXL job, which is most of the traffic, and its keys repeat; so offsets made for a run are kept for the
        keys that run, bounded in bytes, beside the proven-key set (the memo's 4,096 answers are not all run: only
        run keys pay memory).** The bound and its eviction are settled when 9.2 is written (the store's own byte
        bound, plan_disk_cache_gib, is the convention to follow: no fixed count). AUDIT 1 (5dae4988): nothing can
        corrupt offsets (exactness, tree bounds, CSR counts, the zero-byte rule, the merge's tie order and the memo
        verified); LOW: an inverted span unguarded before the axis array, the memo flag set before its build;
        fixed 3de95364. AUDIT 2 (3de95364): no defect; a comment's bound corrected 44294277.
      - **9.1's READING (12-20 21:xx): which simulation a draft runs.** finish_body sets a draft's
        workspace_reuse_bytes to its body's Pool atom (AtomRef{Pool, body}; a trace body's index is a site's `sim`).
        So a draft's simulation is READ from that field's expression: a bare Atom of kind Pool of a capturing
        simulation names it; anything else names none (no offsets: the stage runs on the pool, counted
        `offsets.run.unnamed`). This follows copies: H3's streamed alternative takes its workspace fields from
        the streamed forward's draft (h3_resource_plan.cpp `modes`), so it names that forward's simulation, the one
        its run makes. Plans combined after evaluation (text_embed_plan's forwards in one stage, job.cpp; the
        tagger's grid merge) have no one simulation: a combination drops the source (written where they merge),
        and the run-side check below catches any merge not found.
      - **DECISION 9h (12-20 21:xx): the run checks itself; the per-key proof goes.** The region keeps its live
        sub-spans (offset -> bytes, as OffsetChecker does); a matched allocation whose planned range meets a live one
        is served from the pool instead, counted (`offsets.run.conflicts`) and said at error: a defect read like a
        discard, never a reuse. This proves the run that happens, which the per-key every-pass replay (9a) only
        predicts: a planner defect, a run that frees later than its program (a reference kept longer), a plan
        changed after its answer, all become a counted conflict instead of corruption. The per-key proof would put
        the every-pass replay (H3 decode 850 ms, SDXL denoise 300 ms) on each new key's stage start; it is dropped.
        The daemon's checks (one per variant, every settle check) stay as the measurement they are. A plan whose
        workspace_reuse_bytes differs from the answer's (changed after it) takes no offsets (`offsets.run.changed`).
        Cost: one ordered-map insert and erase per matched allocation (SDXL denoise 57k, the H3 decode 1.09M
        instances a stage), on a pooled allocator.
      - **9.4's DESIGN (12-20 22:xx, code read: Arena::allocate's execution-pool branch and its block path,
        deallocate/free_pool_block_locked_/deallocate_locked_, record_use, retire_execution_pool; gpu_runner's stage
        scopes; FbCudaAllocator's free by address):**
        (1) MADE BEFORE THE STAGE'S FIRST ALLOCATION, OUTSIDE THE ARENA'S LOCK: the runner, where it opens the
        stage's ExecutionScope and committed StageResourcePlanScope, takes the source's offsets (made or kept: up to
        ~150 ms, which under the arena's lock would stall every allocation of the card), builds the StageCursor,
        sets it as the thread's cursor and offers it to the arena for the owner (Arena::offer_stage_offsets). A plan
        whose workspace_reuse_bytes differs from its source's takes none (`changed`); a plan with no source is
        `unnamed`.
        (2) THE REGION IS ONE POOL BLOCK of `region` bytes of the owner's execution pool, made at the first matched
        allocation through the pool's own block path (VMM span, stream_uses_, pool_blocks_, the lane's working
        set: the region counts once, as its bytes), never reused from the cache. A matched allocation is the
        sub-span region.base + offset, kept in the arena's sub-span map (by address, checked BEFORE the pool blocks
        in deallocate and record_use: a sub-span at offset 0 has the region's own address, and only the runtime
        frees sub-spans; the region block is freed by the arena alone).
        (3) STREAMS, conservative first (decision 5's events only if 9.6 measures the need): the region serves
        allocations on its own stream (the first matched allocation's); another stream's is the pool's
        (`other_stream`). A sub-span freed with no other stream recorded frees its range; one another stream used
        (record_use) FENCES its range for the rest of the stage (a matched allocation over it is the pool's:
        `fenced`), and that stream joins the region block's stream_uses_, so the region's own release waits for it.
        (4) 9h: a matched range that meets a live or fenced one is the pool's (`conflicts`, said at error).
        (5) Instances kept to the stage's end (OffsetRule::to_end, complete_rules' homes) are the pool's, so the
        region never outlives its stage; the region is released at the pool's retirement, or at its last
        sub-span's free if one is still held then (a tensor kept past the stage: counted `held`).
        (6) Run-only bytes: the pool's live blocks other than the region, their peak per run (`run_only_peak_bytes`,
        9f's B term).
        (7) Read writing it: MOSS closes its execution pool between the merge and the sampling (moss_pipeline.cpp
        retire_execution_pool, "the first forward opens a fresh one"): a retirement that is not the owner's release
        offers the same cursor to its next pool (a region of its own); only release_execution ends the stage's offer.
        (8) The cursor is walked by the stage thread's plan_repeat, unlocked: a region serves only that thread's
        allocations (another thread's: the pool, `other_thread`).
        (9) drain_lane's stage-boundary report counts a region block as the pool's capacity: its live sub-spans are
        what it retains (else every stage would report its region as a residual).
        AUDIT (9e3648a3, plan side): HIGH text embed's repeated forwards of one shape kept their source (fixed: any
        stage of several forwards takes none); MEDIUM a trace's plans got a source with their own workspace figure
        instead of the variant evaluation's (fixed: the source keeps the evaluation's, so 9h's check sees R4's
        tolerance), the cursor never compared a loop's run count with the program's (fixed: begin_loop takes it),
        refusals were made again at every start (fixed: kept as refusals); LOW variants pinned by memo answers and
        kept entries (fixed: held weakly, a kept hit checked against the source's variant), a training segment's
        rewritten plan kept its source (fixed), the skipped-instance loop three times (one helper); NIT evaluate_core
        made private, a no-op clear removed, `served` moved. All in fca147e9.
        AUDIT (fca147e9/c83208d4, the arena; no overlap path found in the normal flow): HIGH retain_allocation_resource
        took a sub-span's record by its own address, which has none (a convolution output in a region threw: the stage
        failed) -- fixed: a sub-span's resources ride its region block's record, kept to the region's release.
        MEDIUM a pool that outlives its stage (the tagger's) kept a finished cursor's region and orphaned the next
        offer -- fixed: the runner closes its offsets at the stage's end (Arena::close_stage_offsets), and a
        non-final retirement re-offers only within the stage. MEDIUM a match consumed by an instance kept to the
        stage's end left no `unserved`, so a retry took the next op -- fixed. MEDIUM a refused region block ended the
        region for the stage, though the allocator retries such refusals routinely -- fixed: that allocation is the
        pool's (`region_refused`), a later first match makes the region. LOW-MED a fence stream that could not be
        recorded left the region's release without its event -- fixed: the block is quarantined. LOW the report read
        the cursor from another thread and counted a MOSS stage's two regions twice -- fixed: atomic counters, each
        region its own part, the first counting the stage. LOW published sub-spans counted as residual -- fixed. LOW
        report severity by substring -- fixed: a flag. NIT the runner caught std::exception only; the internal
        retirement made private. KEPT FOR 9.6's MEASUREMENT: the region takes the stream of its first matched
        allocation; if that is ever a side stream, the stage's compute goes to the pool (`other_stream`), read in
        9.6 before choosing the compute stream explicitly.
        AUDIT 2 (the fixes, 2026-12-20 22:xx; no overlap path): MEDIUM the quarantine set on an unrecordable fence
        stream did not mark the pool block, which could still be cached and reused -- fixed: the block is marked, and
        free_pool_block_locked_ never caches a quarantined block. LOW-MED a region ended while its block was being
        made (the VMM allocation unlocks) left an orphan block -- fixed: the block is given back like one whose owner
        closed. LOW drain_lane read a held region whose pool had let it go as a whole residual -- fixed: region
        blocks are found through their live sub-spans. LOW a held region's late report read counts the cursor had
        gone on to -- fixed: snapshot when the region ends. LOW another thread cleared the stage thread's retry
        mark -- fixed. KEPT: a sub-span's retained resources ride the region block's record to its final release,
        as every pool block's do (dropping them when the block is cached would free what a stream may still use).
        AUDIT 3 (d208ff18): no overlap, no reuse under a pending stream, no double release in the five fixes; LOW the
        retry mark still cleared by another thread's pool success (two more sites) -- fixed; LOW a quarantined
        region's sub-span at offset 0 (the block's address) was dropped by deallocate's quarantine check, so the
        region never ended or reported and the quarantine said nothing -- fixed: the sub-span is let go of (the block
        stays quarantined) and the quarantine is reported at error; LOW drain_lane undercounted when its index could
        not be made -- fixed: region blocks then read as whole residuals (over, never under).
        AUDIT 4 (7df1af8a): no defect of safety; LOW a quarantine said again at each failing record of the same region
        -- fixed: once a region; a quarantined region's final report is a second error line (its counts), kept.
      - **9.6 READING 1 (12-20 21:39-22:15 local, glucose on 10c4d875..e09c4685, prod traffic):** the run side works:
        SDXL text_encode/vae_decode/vae_encode/denoise/rrdb runs matched 150-50,138 allocations each, 0 conflicts, 0
        lost, 0 failed, run-only peaks 0-69 MiB. DEFECTS found: (a) `held`: every denoise, vae_encode and MOSS/LTX
        stage ended with one live sub-span -- its published output (held reports by site: moss_vae_decode's
        aten::clamp 22.5 MiB, ltx_connect's aten::cat 12 MiB ...): the trace records the outputs' frees after it
        finished, so the plan freed them inside the stage while the run keeps them; the region was pinned past its
        stage (up to 3.2 GiB). A first fix dropping those frees from the trace (52f4eb68) was REVERTED (99dde79b):
        its audit found the to_end home sized for every pass of a loop-made output and the compile's loop analysis
        changed; on glucose regions bloated (moss_init_latent 2,320 MiB from 0.9) and one stage overdrew its plan by
        84 MB. FIXED 8f453ca7 in plan_offsets alone: instances only the root's trailing frees free are to_end, sized
        by their own targets, and every to_end instance takes no room in the region (the pool's at run; the checker
        skips them) -- offline the H3 decode's region 5,477 -> 2,727 MiB, every region within ~0.5% of its live
        peak. (b) `lost` in MOSS dit_sample: the program's `blocks` loop before `sampler_steps` (a forward the run
        took from a cache) -- FIXED 8f453ca7: the cursor skips loops of other names (of two of one name, the one of
        the run's count). (c) `conflicts` in moss_vae_decode (834-28,129), moss_init_latent, moss_hires_encode,
        ltx_image_encode, h3_text_encode: all served from the pool (9h), cause not yet read -- 8f453ca7 names each
        run's first conflict. AUDIT (8f453ca7): MEDIUM the trailing frees include root temporaries freed at the
        stage's end, not only outputs -- KEPT: they are alive to the stage's end either way, the pool serving them
        takes them out of the region (total demand unchanged); `to_end` counts them per run. LOWs: the conflict
        text's default, the loop resync's choice -- fixed; skipped instances inside a skipped loop not counted,
        never_freed/multiplied now exclude trailing to_end homes (reporting only) -- noted.
        (c2) OPEN (12-20 22:2x, glucose on 8f453ca7): moss_dit_sample lost `sampler_steps runs 30 passes, the
        offsets' 4` -- MOSS's step loop is not a symbol (flow_match_sampler.cpp: plan_repeat("sampler_steps",
        Dim(n)), no PlanRepeatCount as sdxl_resource_plan.cpp binds), and its plan's program has 4 passes: the
        offsets are made for 4. To read: how MOSS's plan stands for N steps with a 4-pass trace (its compute scaled?)
        -- then either the step count becomes the symbol it is (SDXL's way), or the cursor maps a longer run's middle
        passes onto the plan's steady window (decision 10c's folding makes the middle periodic). Safe meanwhile: a
        lost cursor's allocations are the pool's.
        READ: MOSS's plan walks a few representative sampler steps (moss_pipeline.cpp "The replay walks two steps
        only"; a stored key's loop: sampler_steps count 4, head 4, no middle, 4 bodies) and its key holds the real
        count (key.count), so the run's count is not the program's by design. FIXED 2150ce09: the cursor walks such
        a loop on planned passes (StageCursor::planned_pass: head alike, tail from the end, a middle folded onto the
        planned middle, a head-only loop's extra passes on its last planned pass); 9h keeps any placement a fold
        gets wrong out of use; `folded` counted. AUDIT (2150ce09): MEDIUM a7b65edc's preference for a loop of the
        run's count fights folding (fixed: the first loop of the name); LOW planned_pass could return -1 (fixed:
        clamped); LOW folded middle passes can rotate onto a live copy (a counted conflict, kept: measured first).
        (c3) OPEN: MOSS dit_sample matched 0 of 6,300-89,857 allocations with skipped 0 and no loop seen by the
        cursor on every run: ba17d426 counts the loops and passes plan_repeat tells it, to read whether its hooks
        reach it.
        (c3) READ (12-20 22:3x, ba17d426's counts): two kinds of MOSS dit_sample run -- (i) 6,300-10,318 allocations
        with no loop told to the cursor at all: a path that makes no plan_repeat (the traced loops absent at run:
        to read which; no region is made, nothing is lost); (ii) 50-step runs, 235 loops and 2,768 passes told,
        lost at "loop blocks entered where its body has no loop of that name left": the first-block cache decides per
        step from the data whether a step runs its blocks, so a folded step's run differs from its planned body.
        FIXED c9608d14 then (its audit: MEDIUM the count tiebreak lost by 98f704d3, LOW a root-level run loop still
        lost) c-next: a loop the planned body lacks (or plans no pass of) is the run's own and is walked THROUGH --
        its passes and ends counted, its allocations the pool's, and when it ends the walk resumes where it was, at
        the root as in a pass; of several loops of the entered name the first, unless a later one's planned count is
        the run's and the first's is not.
        **9.6 READING 2 (12-20 22:5x, glucose on 3536ec6d): a diverging run overdraws its plan.** MOSS dit_sample
        now walked its 50 steps (folded 47, detached 3, 276-279 loops) and matched 76,858-77,297 allocations, but met
        8,092-9,803 conflicts, each the pool's while the region held its range: run-only peaks 1.76-1.86 GiB beside a
        1.34 GiB region, and two stages finished 1.04 and 1.30 GB over plan ([execution-overdraft], the card had
        room). This is 9f(A)'s flaw, not MOSS's: admission funds the pool alone, so any run that leaves its plan pays
        region and pool at once. **DECISION 9f' (12-20 22:5x): shadow before serving.** The run side measures in
        SHADOW first (be110643): the cursor walks and places, the pool serves every allocation, and each placement
        is kept against the pool block that served it, so conflicts, held ranges, folds, detaches and losses are
        measured exactly with no region and no memory risk. A region is served again only (a) for an op whose shadow
        runs show its runs follow its plan (0 conflicts, 0 lost, 0 held over a measured window) and (b) with
        admission funding the region and the op's measured run-only bound together (9f (B)); MOSS dit_sample's folded
        and cache-skipped steps are read in shadow first.
        **9.6 READING 3 (12-20 23:0x-23:11, glucose on fb1b8492, SHADOW, 20 runs):** SDXL text_encode (4,543
        matched), vae_decode (193), denoise_base (50,196, run-only 35-75) and MOSS text_encode (4,874-4,890): 0
        conflicts, 0 lost, 0 held -- these follow their plans. moss_vae_decode: 834 conflicts in 3 of 4 runs, the
        first always two 512-byte aten::empty sites (364, 365) planned at one offset: the run keeps 364 longer than
        its program (a real lifetime difference, (c4)). moss_dit_sample (50 steps): matched 45,669-65,238, conflicts
        9,803-11,849, folded 37, detached 3, lost 0; first conflict two 3 MiB sampler-update tensors (aten::sub 1469,
        aten::mul 1472) at offset 0 -- every extra step folds onto the one last planned step, so an instance carried
        into the next step meets that step's own at the same offset. FIX (next build): a head-only loop's extra
        passes alternate between its last two planned passes, so instances carried one step forward (the update's
        k = 1) take distinct offsets; read in shadow.
        **9.6 READING 4 (12-20 23:1x-23:20, glucose on 997783bc, SHADOW, 64 runs):** every SDXL op (text_encode
        4,543-6,361 matched, vae_decode 192-1,961, vae_encode 143-1,510, denoise_base 50,136-50,196), rrdb (634-635),
        MOSS text_encode and MOSS vae_decode (7,439-24,729 matched) at 0 conflicts, 0 lost, 0 held; h3_text_encode
        1 conflict (two 512-byte aten::resize_, (c4)'s kind); MOSS dit_sample still met the sub/mul pair at offset 0:
        alternating the extra steps over the last two planned passes still lands on the LAST planned pass, the final
        step, whose update is not carried (the plan reuses its range). FIXED 89b7a08a: a loop of bodies each its own
        is walked BY ROLE -- the run's first pass on the first planned, its last on the last, the passes between
        alternating over the planned middle two and ending on the one before the last (n = 4: 0, 1, 2, 1, 2, ..., 2,
        3); a measured region's report is logged at info (a served region's defects at error).
        **9.6 READING 5 (12-20 23:2x-23:30, glucose on 89b7a08a, SHADOW):** the role walk changed nothing: MOSS
        dit_sample 64,919 matched, 10,925 conflicts, the same first pair (aten::sub 1469 then aten::mul 1472, 3 MiB,
        both at offset 0) in every run -- so the fold is not the cause. moss_vae_decode: 834 conflicts on some
        inputs (sites 364/365, 512 bytes), 0 on others (44,789 matched). (c5) OPEN, the next research step: read a
        run's own allocation and free order (Arena run trace, stage_run_trace_directory) against the program for
        these two ops, offline, to tell a real lifetime difference (an op that keeps a tensor longer at run than its
        trace records) from a cursor match to another op of the same size; the window match's choice is the first
        suspect for dit_sample (its steps' bodies differ by the first-block cache), a rule-explained operator's
        recorded free order the first for vae_decode. Shadow keeps both at no cost meanwhile. Glucose is now held on
        one build (4feb545b) for hours: the shadow counts accumulate per op, and P3's window can close items.
        AUDIT (3536ec6d): LOW a run loop opened before a planned loop's first pass still lost (fixed: walked
        through); LOW after a planned loop the run did not make, the rest of its body is the pool's (the scan stops
        at a Loop op) -- KEPT: scanning past a planned loop would let one size match skip a loop the run is about to
        enter (the sampler loop's every allocation then the pool's), a far larger loss than the body's remainder.
        (c4) OPEN: conflicts' first instances are two 512-byte aten::empty sites planned at one offset (moss_vae_decode
        sites 364/365, moss_hires_encode 16/17): the run keeps the first longer than its program -- to read.
      - 9 CODE, in order (each crossed off as written):
        - [x] 9.1 (WRITTEN 9e3648a3: PlanVariant::draft_sim reads it from the workspace field's Pool atom) a draft names its simulation (finish_body's body: PlanDraft and the compiled variant keep it),
          so an answer's plan gets its own simulation's offsets.
        - [x] 9.2 (WRITTEN 9e3648a3/fca147e9 as StageOffsets + StageOffsetsSource::cursor(), made at the stage's start and kept per run key, decision 9a refined; the per-key proof replaced by 9h) `RunProgram` (plan_offsets.hpp): per body the simulation's Alloc ops (site, aligned bytes) and
          Loop ops (node), per loop its name and geometry; `StageOffsets` = OffsetPlan + RunProgram; made with the
          answer's numbers for every fresh memo key, checked by its every-pass replay (OffsetChecker), carried as
          StageResourcePlan::offsets; a failed check refuses them for that key (counted, said).
        - [x] 9.3 (WRITTEN 9e3648a3/fca147e9; begin_loop also checks the run's pass count) `StageCursor` (plan_offsets.cpp): begin_loop(name) / begin_pass(p) / end_loop() / match(bytes)
          -> offset or none; lost state; counters. plan_repeat calls the thread-local cursor's hooks.
        - [x] 9.4 (WRITTEN fca147e9/c83208d4 per 9.4's DESIGN (1)-(9); events (decision 5) deferred to 9.6's measurement of `fenced`/`other_stream`) the arena: the execution pool with offsets takes one region span at its first allocation;
          matched allocations are sub-spans; frees return ranges; stream_uses_ of a sub-span; events on free for
          other streams, waits on overlap (decision 5); run-only to the pool path; the region retires with the pool.
        - [x] 9.5 (WRITTEN fca147e9: offsets.run per op, offsets_run_other) GET /plan `offsets.run` per op; `[plan-offsets-run]` line per stage at retirement (matched,
          run-only, peak run-only bytes, lost).
        - [x] 9.6 (CLOSED 12-21 16:5x) targeted test on glucose (MOSS, SDXL, LTX, upscale sets), read 9.5; then 9f (B).
          The shadow condition of decision 9f' (a) holds for EVERY op over 12-21's readings on glucose: 0 conflicts,
          0 lost, 0 held, 0 unplanned (bar (c5g)'s one denoise_base run, not recurred since) in 592 runs (40fc6ab6),
          112 (1eeccd87), the 7b848371 and 2cff7620 boots (401 runs, every family: SDXL text / denoise / vae, MOSS
          text / init / dit / decode / enhance / hires, H3 text / image / dit / vae / audio, LTX connect / text /
          image / dit / vae, Anima, gemma4, rrdb), and the cursor's perfect-run test passes on every stored key
          (1,122 keys, 0 defects). run_only and run_only_peak per op are measured (GET /plan offsets.run).
        - [ ] 9f (B) admission funds the region and the op's measured run-only bound (AtomKind::Region beside Pool;
          workspace_prewarm off for a stage with offsets), and the region SERVES per op once (a) holds for it --
          the -24..-42% of READING 6 reaching admission. Design first (the bound's source and its window, the
          atom's evaluation, the per-op gate and its revocation on a conflict), researched and audited.
          **9f (B) DESIGN QUESTIONS (12-21 17:3x, read from the code):** admission charges a stage's
          workspace_bytes() = input_copy + transient_load + workspace_reuse_bytes + library_workspace when
          workspace_reuse_bytes is set (stage_resource_plan.hpp) -- workspace_reuse_bytes the Pool atom of the
          draft's simulation (the 4x-bounded best-fit pool). (B) replaces that term, for a PROVEN key, by region +
          the key's run-only bound. Q1 WHEN THE REGION IS KNOWN: StageOffsets (its plan.region) is made at the
          stage's start (StageOffsetsSource::cursor, kept per run key), after admission; admission needs it at the
          answer -- the region is a pure function of the variant and bindings (plan_offsets at the evaluation's
          numbers), so it can be evaluated with the answer for a proven key (its cost, 1-3 ms, already paid at the
          stage start: made once, kept, the start reuses it). Q2 THE RUN-ONLY BOUND: a MEASUREMENT, never a guess
          (owner rule: no guessed sizes in admission) -- per kept key (memo key + card + simulation, the kept
          set's key), the runs' run_only_peak_bytes (every pool block beside the region live at once: run-only
          allocations, inputs' copies, off-program work, other threads') recorded at each region retirement; its
          bound the maximum over the key's runs. Open: whether one key's runs vary in run-only peak (data-dependent
          kernels: cuDNN algorithm workspaces, topk, NCCL-free here) -- read the per-key spread from the kept
          set before deciding the window and whether the maximum suffices. Q3 THE GATE: a key is proven after N
          shadow runs at 0 conflicts / 0 lost / 0 held / 0 unplanned (N read from the spread, not chosen), and
          serves its region from then; a conflict, loss or unplanned at a serving run revokes it to shadow and its
          admission back to the pool figure, said at warning. Q4 THE OVERDRAFT: a serving run whose run-only peak
          passes its bound is an overdraft the arena already handles (reclaim ladder, PlanOverdraft); it revokes
          the key and is counted. Q5 FIDELITY of the region itself: the region is the planned live peak (offsets
          sized exactly), served as one span per stage -- the pool's 4x reuse bound is what (B) removes. Research
          owed before writing (owner rule): static memory planning in production systems -- TVM's / XLA's buffer
          assignment, PyTorch's CUDA-graph private pools and torch.compile's memory planning, TensorRT's
          IAlgorithm/workspace and its activation offsets, MLIR's bufferization -- how they bound the allocations
          a static plan does not cover (library workspaces, data-dependent kernels) and how they gate a plan's use.
          **RESEARCH (12-21 17:4x).** TVM's Unified Static Memory Planning (RFC 0009) plans offsets inside one
          workspace buffer from tensor sizes and relative liveness alone -- our region's model. Levental, "Memory
          Planning for Deep Neural Networks" (arXiv 2203.00448) and the MILP formulations (Burrello et al., TinyML
          fused-depthwise tiling, arXiv 2303.17878) place known lifetimes and sizes, minimising the peak offset;
          the MCU compiler te-comp (arXiv 2611.03710) reports SRAM as arena + scratch -- the scratch a separate,
          declared term. TensorRT bounds what the static plan does not hold BY DECLARATION, not measurement:
          IBuilderConfig::setMemoryPoolLimit(kWORKSPACE) caps library workspace, and tactics needing more are
          excluded at build; the execution context then allocates exactly what the chosen tactics need (NVIDIA
          TensorRT 10 troubleshooting guide). PyTorch's CUDA-graph private pools (cudagraph trees) fix addresses per
          input shape and keep eager and graph pools apart (torch.compiler_cudagraph_trees). THE PRINCIPLE THEY
          SHARE: whatever a static plan does not place is planned as its own declared term, never bounded by
          observation. Ours already has those terms -- library_workspace_bytes (the operator uses' workspaces),
          input_copy_bytes, transient_load_bytes, the merge's max term -- and 12-21's work moved the rest into the
          program (reduction staging, stage inputs, off-program work). DECISION 9f (B): a proven key's admission
          charges region + those declared terms; the residual run-only peak (what is still neither placed nor
          declared) is MEASURED per kept key as a stopgap bound with revocation, and each op's residual is a defect
          to drive to zero (read per op; its causes planned, as (c5)-(c7'') did), never a margin. FIRST STEP
          (measurement only, no admission change, deployable): the kept set records per key its runs, their
          run_only_peak_bytes (max and spread) and their conflict / lost / unplanned counts, served in GET /plan --
          the data that sets N and shows each residual. Then the gate and the Region atom.
          FIRST STEP WRITTEN (12-21 18:0x): the cursor carries its kept key (StageCursor::kept_key, set by
          StageOffsetsSource::cursor); a region's retirement records its run under that key (record_kept_run:
          runs, defective runs -- a conflict, loss or unplanned put-back -- and the residual run-only peak's min and
          max; only regions that walked the program, a merge's off-program pool not one); the entry's measurement
          goes with it when the kept set forgets it. GET /plan serves per op `offsets.kept` {keys, runs, defective,
          varying (keys whose residual differed between runs), residual_max_mib, spread_max_mib}. Deployed with the
          held commits (5e58432a, 23aba476); the P3 window restarts with it.
          AUDIT (7d7baff6, sonnet): no critical or high; no path takes the kept lock then the arena's (offsets_for
          runs between the kept lock's two scopes). MEDIUM -- `defective` is not the arena's log flag (which calls a
          shadow conflict a measurement): BY DESIGN, it is Q3's gate (a shadow conflict = a served run would have
          overlapped), now stated; and it missed a failed region and a held range: FIXED. MEDIUM -- the unit is the
          region, not the stage (a stage's second pool records too): BY DESIGN (the sampler's region is the one
          admission funds), stated. LOW -- the GET /plan summary walked the kept set under its lock while
          retirements wait: FIXED (rows copied under the lock, summed outside). LOW -- noexcept over a lock: FIXED
          (caught). LOW (an evicted key's measurement restarts when made again; a key past the bound is never
          kept, never measured): accepted, stated. NIT (bytes omitted family/op): FIXED.
    - [ ] 10 the periodic per-pass model for loops (denoise, text encoders).
    - [ ] 11 measured on glucose against the 4x pool; audited.
  - **FINDING (12-19 11:25): the diagnostic slowed a prod job.** pool_trace at 30 MiB logged 3,300 records
    a minute with a 40-frame backtrace each during MOSS job 35634669's dit_sample (21 minutes, 72,459
    records). The trace is off again (conf restored from the copy taken before it); glucose restarted at
    11:26 without it. Rule for the next use: a threshold high enough to log only the sizes in question, and
    only with no prod jobs on the card.
  - **FINDING (12-19 11:29): the placement stalls were the diagnostic too.** With pool_trace on, placements
    held the scheduler 0.3-2 s (`[tick-slow]`) while other stages planned. Rerun on the 11:26 boot, trace off:
    8 MOSS jobs at 8 new sizes (fb_diag_moss_sizes.jsonl), 203 template+verify plans, 0 `[tick-slow]`, and
    perf on the scheduler thread (-F 199, the whole burst) took 98 samples, about 0.5 s of CPU. Verification
    runs on the plan workers as designed; the trace's backtraces (taken under the arena's lock, and in
    plan-side traces) were what held placement. Closed: not a defect of the plan system.
- **E22 (H3 text encode overdraft): NOT REPRODUCED on a fresh boot (12-19 11:29).** A long prompt (91 words,
  fb_diag_h3_long.jsonl, 25 frames, 4 steps, cuda:0) on the 11:26 boot: text encode planned 14,497,611,776 /
  910,163,968 against peak 14,496,561,664 / 910,027,264 (1.1 MB unused), every stage inside its plan. The
  reading it came from was on a long-running daemon, where the unbounded reuse that caused E21 makes any
  stage's layout depend on what the run happened to allocate. E22 stays open until the P3 readings on the
  E21 build show no H3 overdraft.
- [x] **E22** (FOUND 12-19; CLOSED 12-19 19:40: 0 overdrafts in 13,177 stage runs, 48 H3 text encodes, on the 4x build) **h3_text_encode text-only: plans of 750-762 MiB are 170.2 MiB short, every
  time** (17 stages 12-18 10:28 to 12-19 09:34, cuda:0, peak 920-932 MiB). The stage holds three 250 MiB spans
  (262,144,000) and plans counting three (906-972 MiB) fit; those miss by 0.1-0.4 MiB, also a defect (a second,
  small term). Vision-path plans (800-1040) fit exactly, apart from one 189.5 MiB at plan 1012.8 (12-18 00:30). A
  short text-only prompt reproduces it on every run: the first test of the build carrying fe0dee3d.

**P3 READING 12-19 11:12 local (glucose restarted 10:56 on f5c43eb3, the build carrying 9.1's VAE label fix and
E21/E22's pool trace; the window and the plan store restart with it: 16 minutes, the E21/E22 diagnostic runs in
it).** 0 `[plan]` discard lines and 0 `[plan]` warning or error lines in every log segment of the day's three
daemons (10:25, 10:37, 10:56); `/api/v1/plan` at 17:09:50Z: settle_checks 344, differences 0, refusals 0, errors 0,
failures 0; keys 60, variants 66, traces 197; 0 discards on every op. Overdrafts (now read): none in this window's 18
stages so far; the 10:37 daemon's window: moss_text_encode 2 of 5 (E21's first-run case, my diagnostic runs). Traces
in the window are all first ones ("no variant yet") for the H3 diagnostic; the 10:37 window (25 minutes of test bot
traffic and diagnostics): moss_dit_sample 90% template answers, moss_init_latent and moss_text_encode 88%, the
R3 traces each served by a further variant. (The reading's per-hour deltas across a restart are meaningless: the
counters restart with the daemon; it now reads one daemon's window at a time.) No item closed: items 3, 4, 5, 8, 9,
11, 12 need hours of 0 discards with the trace rate settled on serving traffic, and E21/E22 are open defects.

- [x] **E31** (FOUND 12-21 17:56 on glucose, 7d7baff6's 30-min reading; FIXED, next build) **"No CUDA context is
  current to the calling thread" (CUDA_ERROR_INVALID_CONTEXT from cuCtxGetDevice) at error level.** The backtrace:
  Dispatcher::warm_sdxl_checkpoint_host (a host-preparation thread, never in CUDA) -> ModelPool::reserve_host ->
  evict_to_fit_ -> retire_locked_ -> Gpu::retire_row_and_vacate_ -> CardResidency::forget -> the row's unload hook
  drops a streamed Anima Qwen3 -> ~Qwen3ModelImpl -> ~StreamedBlockSequence -> ~BlockPrefetcher -> a member's
  c10::cuda::ExchangeDevice -> cudaGetDevice with no context current. Not from 12-21's changes (the path is the host
  pool's eviction); first sighting in today's logs. FIX (the convention of stage.cpp's take and gpu.cpp's capacity
  read: attach_cuda_thread, which makes the card's primary context current only when the thread has none):
  Gpu::retire_row_and_vacate_ attaches first (every retirement destroys its model on the asking thread), and
  ~BlockPrefetcher attaches too (destroyed wherever its module's last reference drops).
  AUDIT (bc4f036b, sonnet): no deadlock (the pool lock is released before unload; the attach precedes the
  residency lock). MEDIUM -- ~StreamedBlockSequence synchronises and destroys its host sources' events BEFORE
  ~BlockPrefetcher runs, so the prefetcher's attach came too late for a sequence dropped off the retirement path:
  FIXED, the sequence attaches first. MEDIUM -- both attaches swallowed a failure (a false query, a lost card's
  throw): FIXED, one helper attach_cuda_thread_or_say (cuda_thread.hpp) says it at error and never throws, used at
  all three sites. LOW -- the attach makes A context current (a thread already in CUDA keeps its card; the
  destructors' guards select their own): the comments say so now. LOW (the attach is sticky on host threads, as at
  the other attach sites): accepted, the convention. Other model-shell drops off the retirement path (a pool's
  teardown) are covered where the CUDA-owning destructors attach themselves.
**9f (B) FIRST READING (7d7baff6, glucose 17:30-18:00 local, 24 ops, 471 region runs):** every op's kept keys at 0
defective but one denoise_hires run; residual peak IDENTICAL across a key's runs in all keys but denoise_base (12 of 41
keys vary, by up to 56 MiB), denoise_hires (1, 0.5 MiB), moss_dit_sample (1, 1.9 MiB), moss_vae_decode (2, 2 MiB) --
the residual is a deterministic function of the key almost everywhere. Residual maxima (MiB), the per-op defects to
drive to zero: h3_vae_decode 5,786; rrdb 1,161; ltx_text_encode 1,045; moss_dit_sample 667; ltx_vae_decode 572; SDXL
vae_decode 209; denoise_hires 119; gemma4_vision 115; h3_dit_sample 103; denoise_base 72; h3_audio_decode 61;
moss_vae_decode 67; moss_init_latent 58; vae_encode 52; the rest under 30. NEXT: each large residual read to its
cause (which allocations are the pool's beside the region -- a capture's run-trace pool lines) and planned or
declared, largest first (h3_vae_decode); the one defective denoise_hires run read.
**9f (B): THE RESIDUAL WAS MIS-MEASURED (12-21 18:3x).** h3_vae_decode's 5,786 MiB "residual" came from 4 run-only
allocations: its decoded frames -- instances kept to the stage's end, which the pool serves by design and the plan
DECLARES (its outputs). run_only_peak counted every pool block beside the region, declared or not: inputs'
copies (input_copy_bytes), off-program work (the merge's term), outputs kept to the end -- all the plan's own terms,
not 9f (B)'s residual. FIX: the arena classes each pool block beside the region at its allocation (the region
branch sets a thread-local `t_pool_declared`, the same call's pool path takes it): DECLARED when the match consumed a
site kept to the end, the allocation is an arriving input, or off-program work (a retry keeps its match's class,
StageRegion::unserved_declared); remembered by base (declared_blocks) so its free subtracts from the right count.
run_only_peak is now the UNDECLARED residual (run-only program instances, other threads' blocks); declared_peak
reports the rest (StageRunCounts::declared_peak_bytes, the run line, GET /plan). The kept keys' residual is the
undeclared one. Expected: h3_vae_decode's residual near 0, its declared peak the frames.
AUDIT (ad289212, sonnet): no critical or high. MEDIUM -- "declared" lumped every instance of a site kept to the
stage's end with outputs, but a to_end site is any instance alive at the trace's end (plan_offsets.cpp's trailing
frees and complete_rules): a temporary the trace holds to its end, undeclared by any plan field, was filed out of
the residual -- the split could understate it: FIXED, four CLASSES apart (StageRegion::note_pool_block, PoolClass
RunOnly / Kept / Input / Off, each pool block remembered by base with its class and bytes): run_only_peak (the
residual), kept_peak (to be compared against the plan's output_bytes: the excess undeclared), input_peak
(input_copy_bytes), off_program_peak (the merge's term), each in the run line and GET /plan. MEDIUM -- a refused
region-making set its retry's size without its class: FIXED (MakingRefused files it). LOW -- a pool block freed
after its region (a kept output) subtracted from the NEXT region's run-only count: FIXED, a free subtracts only
from the region that filed the block (by base). LOW -- the pool paths' off-program test lacked the region
branch's thread test: FIXED, the same predicate. NIT (a duplicate base would double-count): FIXED (an existing base
is filed run-only, never added twice).
AUDIT 2 (44a9a92c, sonnet): no MEDIUM+; every removed name has no user left; each path's class verified. LOW -- the
run line's `off_peak_mib` against GET /plan's `off_program_peak_mib`: FIXED (one name). LOW -- an input the pool
serves at its matched site was counted run-only (its bytes filed Input): FIXED (an arrival). NIT (a block that
cannot be filed stays in the run-only live count: the residual overstated, bounded, unreachable in practice):
accepted.
**9f (B) READING 2, THE FOUR CLASSES (44a9a92c, glucose 18:09-18:49 local, 16 ops with kept runs, 553 region
runs):** the undeclared RESIDUAL (MiB, max over keys): 0 for h3_vae_decode (its 3,271 MiB are KEPT: the frames),
moss_dit_sample (kept 580, off-program 101: the merge), h3_audio_decode, SDXL text_encode, vae_decode (kept 208),
vae_encode (kept 52, input 16), h3_text_encode; small: h3_image_encode 8, moss_text_encode 10, h3_dit_sample 20,
moss_vae_decode 36; the remaining residuals -- each a defect to plan away -- rrdb 138 (kept 322, input 35),
denoise_hires 112.5, denoise_base 56 (7 of 25 keys vary, spread 56), cohort_base 56. Spread 0 in every op but
denoise_base. Defective: 2 runs in 553 --
- [x] **(c8) h3_text_encode streamed: two sites held past the pool's retirement** (CLOSED 12-24 15:4x: 85 h3_text_encode runs over the day, held 0, undeclared 0) (held=1: site 4963 aten::add 8.5
  MiB, site 4964 aten::empty 0 MiB; matched 4,182, 0 conflicts) -- most likely the stage's published outputs (states,
  tags) placed in the region where the plan should keep them to the stage's end (sim 2, the forward_trace's draft):
  read the stored program's rules for those two sites (plan_eval_bench --sites) before any change.
  READ AND FIXED (12-21 19:0x): site 4963 (sim 2) is made in loop body 64 -- the last layer's residual add, which
  encode_embeds_mrope returns as the states output -- and freed at the root, outside its body; site 4964 (the tags'
  0-byte upload) at root op 4822, freed at 4838 of 9,302. The root's trailing frees (plan_offsets.cpp walk: an
  instance they free is to_end, the pool's -- outputs dropped after the trace) were found from the root body's END
  over every op of every simulation; after the streamed forward (sim 2) the H3 text plan traces
  qwen3_stream_layer_bytes's per-layer scopes (h3_resource_plan.cpp, the loader's entry bytes), whose allocations
  come after sim 2's output frees -- so those frees were not trailing, the outputs got region offsets, and the run
  (whose outputs outlive the stage, published) held them past the pool. FIX: the trailing position is the
  SIMULATION's -- after its last own op (an allocation of its, an operator use of a draft that runs it
  (ProgramUse::drafts against draft_sim), or a loop holding either, nested loops read once a loop); another
  simulation's ops after it never hide its trailing frees. Expected: streamed h3_text_encode held 0.
  AUDIT (b3c6bd87, sonnet): no critical or high. MEDIUM -- a use no draft attributed to any simulation counted as
  EVERY simulation's own, so a use made outside any draft's scope after the streamed forward (H3's per-layer
  streaming-size scopes, if they trace an operator) would still hide sim 2's trailing frees -- the fix defeated:
  FIXED, a use not attributed to this simulation is another's, unless the program captures only one simulation
  (the old rule's, kept exactly there). MEDIUM -- in a multi-simulation program an EARLIER simulation's tail
  temporaries (freed after its last own op) now go to_end with its outputs: the pool's, not the region's -- correct
  but imprecise (finish_trace marks outputs by no op of their own); OPEN as (c9): record a trace's outputs as such
  (a site flag beside `input`), and make only their frees, and never-freed sites, to_end. LOW (a free-only loop or
  a non-capturing simulation's allocations no longer stop the scan in a one-capture program): consistent with
  "dropped after the trace's last own op"; accepted. NITs (dead check, the member's comment): FIXED.
  AUDIT 2 (4a65d575, sonnet): MEDIUM (PLAUSIBLE) -- a use's drafts do not say which simulation made it: H3's
  streamed alternatives are COPIES of the resident draft (modes(): traced_plan the outer plan's), so every use the
  outer scope records -- the per-layer streaming-size scopes' after the forward among them -- is attributed to
  sim 2's drafts and would still stop sim 2's scan: FIXED, in a program that captures several simulations a use is
  nobody's own (a simulation's uses precede the allocations they write, so its last own allocation or loop is past
  them); in a one-capture program every use is its own, as before. Read across every family's resource plan: no
  one-capture program has a non-capturing body after its forward (SDXL's, MOSS's, LTX's, the H3 DiT's weight
  scopes all run paused or before the forward), so the one-capture rule is the old one in practice; the doc's
  "unchanged" claim removed (a free-only loop or another body's allocation at a one-capture root's tail no longer
  stops the scan: more frees to_end, the pool's -- conservative). NIT (a loop already found own scanned its other
  bodies): FIXED.
  BUILT (2f435630; 629929ae's own build failed -Werror -- an unbraced loop scan, braced) and WALKED (12-21 19:4x):
  the stored H3 text programs' drafts now walk sim 2 (streamed) with 17 instances to the end (the outputs) beside
  the resident sim 1's 17, 4,719 matched, 0 missed / skipped; the whole store 3,277 perfect-run walks,
  1,251,925,627 allocations, 0 cursor defects (3 keys "cannot be read": the new build's store replaced the old
  directory mid-walk -- deleted, not defects). Glucose restarted on 2f435630; held=0 on streamed runs to read.
- [x] **(c9) A trace's outputs as such (from (c8)'s audit):** a site flag `output` (finish_trace's outputs, stored with
  the variant as `input` is), the to_end rule exact (an output's free, or never freed) rather than positional, so a
  simulation's tail temporaries keep their region offsets. Research the store format's versioning first.
  CLOSED 12-24 17:5x -- NOT NEEDED, decided from the code and the readings: the store needs no versioning (keyed by
  build id, plan_store.hpp). The positional rule IS the exact one: rule.to_end = a root free after the simulation's
  last own op (plan_offsets.cpp, trailing_ -- since (c8) counted over the simulation's own ops only), i.e. an
  instance alive when the program ends; at run such an instance -- an output, or a tail temporary (a decode's last
  feature map, a final cat's chunks) freed by the C++ scope after the stage's last kernel -- is alive at the
  program's end just the same, the pool's, kept_to_end's. An `output` flag would separate the two kinds but both
  belong to the same term; giving a tail temporary a region offset would hold it in the region past the program,
  as (c8) found wrong. Readings: every proving run satisfies run_only == to_end - to_end_inputs (region_verdict),
  the E49(b) keyframe runs among them once the pad's hidden copy was gone (17:29); no to_end misclassification in
  any reading since (c8).
- [x] **(c5g) RECURRED as denoise_hires (1 run in 33):** (CLOSED 12-24 15:4x: 251 denoise_hires / cohort_hires runs over the day, conflicts 0, unplanned 0) 2,105 conflicts and 20 unplanned, first `site 3680 aten::empty
  +14745600 meets site 3672 aten::empty +7372800, placed 2 before at pass 6 body 12 op 0; at sampler_steps 0/5->0
  blocks 7/9->7 body 13 next op 10` -- the same rare SDXL class as (c5g)'s denoise_base: a capture of that run owed.
  CAPTURED (12-21 20:56-21:36, the op-named capture, logs/plan_traces_ops; stage 35722008~363.0#2 denoise_base on
  cuda:1, a template+verify answer): 1,240 conflicts, 40 unplanned, 840 skipped, first `site 3477 aten::empty at 0
  +7372800 meets site 3472 aten::empty_strided at 0 +7372800, placed 3 before at pass 4 body 10 op 31`. READ against
  a clean run of the same program (35722100~400.0#2) and the key's program (plan_eval_bench --sites, key
  3691a12a…): body 10 makes, after site 3468, sites 3469 (op 23, freed at 28 after `use 14`), 3470 (op 24), 3471
  (op 26, freed at 27), 3472 (op 31, freed at 36), 3473, 3474. The CARD makes three of them -- 3470, 3472, 3474 (the
  clean run's m-lines) -- never 3469, 3471, 3473. The cursor matches by SIZE: at the clean run's size 3469's bytes
  are not the next allocation's, so it is skipped; at this run's size they ARE (7,372,800 both), so the card's first
  allocation took 3469, the second 3470, and the attention block's residual add took 3472 -- planned dead at op 36,
  its offset reused by 3477 -- while the residual lives on: the conflict, and the run off its plan to the next resync.
  The class is general: any planned instance the card does not make, beside an allocation of its size, misleads a
  size-only cursor. TWO defects: (1) 3469 (and the workspaces 3471 / 3473) are allocations the Meta trace makes and
  the card does not -- the plan over-holds them, and they are the size coincidence's bait; (2) the cursor cannot tell
  a coincidence. NEXT: (1) read 3469's maker in a TRACED denoise_base plan (capture running: plan store off for one
  boot, logs/plan_traces_den) and make Meta and the card make the same; (2) research the cursor's disambiguation
  (sizes alone vs. the allocation's operator, which the card knows only with an observer).
  (1) READ (capture 9, 12-21 21:43-21:47, logs/plan_traces_den: a traced denoise_base plan, stage 35722956~39.0#2,
  beside its run): the card's matches skip the same program sites in every ResBlock body (ops 6->10, 10->16, 20->24,
  24->31). The plan's allocations there, by the trace's operators: GroupNorm's statistics, its output, then
  `aten::contiguous(ChannelsLast)` -> clone -> `empty [320,320,3,3]` (1,843,200 B: the CONVOLUTION WEIGHT copied to
  channels-last), the convolution's output, a 0-byte `empty` (cuDNN's zero workspace), the add. The card makes none
  of the copies: the resident loader packs every convolution weight channels-last at its finish
  (sdxl_components.cpp, "instead of on every forward"); the plan's Meta UNet (make_sdxl_unet_shape) left them
  contiguous, so its trace copied each weight before each convolution -- planned instances the card never makes
  (the cursor's `skipped`, 800+ a run), the bait of (c5g)'s coincidence (3469 there = such a copy whose bytes
  equalled the next output's). The 0-byte site is already passed by the cursor (a zero-byte site is no allocation
  the arena sees, plan_offsets.cpp).
  FIXED (root, e6ee5a89): the plan's UNet is made as the loader leaves it on the card. ONE packing function,
  pack_sdxl_convolutions_channels_last (sdxl_components), serves the loader's finish and the plan; ONE plan model,
  sdxl_unet_plan_model + sdxl_unet_plan_card_weights (sdxl_resource_plan), serves the denoise plans and training's
  three plans (train_stages' copy of the same bookkeeping -- layout, first upload, fp8 expansion, repack bytes --
  removed; its fp8 expansion now outside the trace as the denoise one was). Resident plans pack; a streamed plan's
  blocks arrive unpacked from the host, as the card's do (training requires a resident UNet: packed). Expected:
  denoise skipped -> 0, (c5g) gone with its bait, the plan no longer holding a weight copy per convolution.
  (2) the cursor's disambiguation stays open as a question: with the plan exact, a size coincidence has no bait.
  AUDITS of e6ee5a89 (no defect read) and 63de2bda (a post-condition on the pack's real strides: no defect read).
  INCIDENT -- REVERTED (12-21 22:24, 2dc0e5c3 / 19e3e2c9): on glucose (prod traffic) every SDXL denoise failed
  `convolution geometry omitted from stage plan` (18 in the log, retryable/invariant: re-queued). The plan declared
  every UNet convolution with CONTIGUOUS weight strides ([320,4,3,3]: [36,9,3,1]) where the card's are channels-last
  ([36,1,12,4]). Why (meta_operator_plan.cpp, the convolution's planned use): a weight already in the suggested
  format is its own normalised operand, so its layout is `trace->layout_of(weight)` -- the layout the TRACE recorded
  for that tensor when the plan's load made it (body 0, `aten::empty`, contiguous). The pack ran outside the trace
  (PlanTracePause) and rebound the same TensorImpl: its real strides became channels-last, its trace entry stayed
  contiguous. Before, the per-forward copy was a NEW tensor the trace explained as dense channels-last, so the
  declaration matched the card through the copy. The post-condition (real strides) could not see it; neither audit
  read the trace's layout table. LESSON: a plan's weights are what its LOAD program makes; changing them beside the
  trace desynchronises the trace's layouts from the tensors. FIX DESIGN (next): the planned load runs the loader's
  own finish (the pack) INSIDE the trace's load body, so each weight's entry is the packed one (the repack's
  transient then the load program's own, measured). To read first: how the denoise plan's body 0 makes the UNet
  weights (which call, which module) and whether training and cohort plans share it. A test BEFORE any build
  reaches glucose: a Meta plan of one SDXL key whose declared convolution geometry is compared with the card's.
  FIX (12-21 22:5x): the reverted change reapplied (136774ee / 893898e4) WITH the trace kept in step:
  PlanTrace::resync_rebound(tensor) -- a tensor the trace knows that was rebound while it was paused gets its own
  constant layout as its entry again (its sizes must be the entry's, else the trace fails). The plan's weight work
  beside the trace (sdxl_unet_plan_card_weights: the fp8 expansion and the resident pack, under the pauses) is
  followed by a resync of every parameter and buffer; the post-condition now reads each convolution weight AS THE
  TRACE READS IT (fb::is_contiguous asks the active trace's layout) and throws if one is not channels-last there.
  The resync also closes the same latent hole in the fp8 expansion (dense weights rebound beside the trace on a card
  without fp8 cores). TEST BEFORE ANY CARD: plan_rules_check `--only rebound` (check_rebound_weight): a weight the
  trace made, packed while paused -- without the resync the planned convolution must declare the stale contiguous
  strides (the incident reproduced), with it the channels-last ones; both with no weight copy.
  AUDIT (136774ee / 893898e4 / 467cd406, sonnet): HIGH (while SDXL fp8 stays off: latent) -- resync_rebound failed
  the trace on a SIZE change, and fp8 UNets make them beside the trace (prepare_fp8_shell binds a conv's or a
  linear's weight to [0]; expand_fp8_to_dense empties weight_fp8 / weight_scale): every fp8 template trace would
  have failed, and its key persisted exact-only. FIXED: a rebind's new sizes are taken as its new constant self;
  only an entry in symbols (a stage tensor, never a weight) fails. LOW -- the test read no trace failure and no size
  change: FIXED (trace.failure() asserted; a [8] shell rebound to [0] and resynced). LOW -- the return value on a
  failure: subsumed. Verified OK: the model is built inside the trace (ShapeModuleConstructionScope does not pause
  it), the conv rule then takes the resynced entry (contiguous(ChannelsLast) returns the same impl), denoise, cohort
  and training all resync, 1x1 / fp32 / shell convolutions cannot trip the post-condition.
  AUDIT (bd59eb70, sonnet): MEDIUM (plausible) -- the stale branch might fail its trace through the contiguous rule:
  RUN, it does not (plan_rules_check --only rebound 12-21 23:0x: 6 checks PASSED -- the stale branch declares
  [36,9,3,1] with no trace failure, exactly the production incident; the resynced branch [36,1,12,4]; the [8]->[0]
  shell resynced; no weight copy). LOW -- a duplicate of any_symbolic: FIXED (the existing helper used). LOW -- a
  symbolic entry rebound now fails: intended (none in production: weights are constants).
  DEPLOYED to glucose 12-21 22:40 (0cf29b2a; plan_rules_check --only rebound PASSED on the built binary first):
  the first SDXL denoise runs 0 `geometry omitted`, 0 errors, conflicts 0 and SKIPPED 0 (was 800+ a run: the weight
  copies the card never made) -- matched 17,656 / 50,220. The bait of (c5g) is gone; (c5g) closes when a day of runs
  shows no recurrence. Remaining: denoise_base run_only_peak 56.2 MiB (54 run-only allocations a run): next read.
- [x] **(c10') A loop the trace announces and the run does not (CLOSED 12-24 17:5x: every op it named reads run_only_peak 0.0 over the day -- ltx_text_encode 160 runs, denoise_base 1,358, moss_vae_decode, moss_text_encode; moss_dit_sample 1,868 of 1,869; the day's residuals left are E54's) (capture 10, 12-21 22:45-23:25, logs/plan_traces_ops,
  op-named):** per-op run-only peaks on the channels-last build (MiB, median / max): ltx_text_encode 1,117 / 1,261,
  denoise_base 56.2 (47 of 81 runs), moss_vae_decode 4 / 36, moss_text_encode 7.8 / 9.3, h3_dit_sample 4.8,
  h3_image_encode 3.4; every other op 0; conflicts 0 and unplanned 0 everywhere. LTX READ: the cursor matched every
  allocation to site 8472 (the encoder's last norm) and none after -- lost 0, skipped 0 -- then 96 small `addmm`s
  and the second prompt's whole RMSNorm block (394 MiB fp32 `pow` / `mul` / `empty`) all the pool's. Cause:
  ltx_text.cpp linear_streamed traces its projection tiles as `plan_chunks("ltx_text_projection_tiles")` on Meta
  but runs them on the card as a plain `for`: the run never entered the trace's loop, so the scan stopped at it
  (StageCursor::match: "the simulation's own loop owns what follows") for the rest of the stage. FIXED: the card's
  tiles run inside the same plan_chunks (InPlace), each pass checked to be the slice streamed for it. No other
  Meta-only loop found (every plan_chunks / plan_repeat call beside an is_meta() test read: h3_qkv_owned's is
  unconditional). MADE VISIBLE: StageCursor counts `loop_stops` (an allocation no site took because the scan met an
  own loop the run had not entered), in the run line and GET /plan offsets.run -- this class showed only as
  run_only before. NEXT: denoise_base's 56.2 MiB; moss_dit_sample's 135 skipped a run (planned instances the card
  does not make: (c5g)'s bait class); moss_vae_decode's run-only `aten::empty` (1.9-16 MiB, hundreds a run).
  AUDIT (36e110d0, sonnet): MEDIUM -- loop_stops counted ANY unmatched allocation standing before a served loop (a
  kernel workspace, a stray before a loop the run then enters): FIXED, counted only when a site of the allocation's
  size is planned past that loop within the window. LOW -- a pool retry of a no-match counts again (match is
  re-run; `unserved` is set only for a consumed to-end match): kept, documented (a diagnostic, inflated only under
  memory pressure). LOW -- a throw in the tile body leaves issued ring slices unconsumed: as before (the stage's
  failure path owns the ring). LOW -- the pass-count check after the loop could never fire (plan_chunks' passes are
  ceil(out_features / rows) = the slice count): removed; the per-pass offset check stays. Verified: plan_chunks on
  the card runs every pass in order (InPlace skips only under Meta planning), the slices' Ring-lifetime allocations
  never reach the cursor, the log format's placeholders match its arguments.
  READ (denoise_base 56.2 MiB): the residual is not the run-only allocations' own bytes (5.8 MiB in a 0-MiB run) but a
  burst of `aten::empty` made and freed at once at the stage's start, before the program's first match (7-59 MB
  each, activation-sized: 29,491,200 / 58,982,400 / 44,236,800 B in a 1024x1024 run) -- the operators' preparation
  on the card (the library uses' setup: a candidate's real buffers), off the traced program, declared by the plan as
  library_workspace yet filed run-only. NEXT: find the preparing call (which use allocates activation-sized buffers
  at its prepare) and run it under StageAllocationScope(OffProgram) like the MOSS merge, its bytes then counted as
  the declared term they are.
  FOUND: the burst's sizes are the UNet's CONVOLUTION WEIGHTS (1,843,200 = 320x320x3x3 fp16 ... 58,982,400 =
  1280x2560x3x3), each made and freed in turn: the resident loader's finish packing them channels-last
  (pack_sdxl_convolutions_channels_last, under LifetimeScope(Transient), so through the stage's execution pool)
  when the UNet loads inside the denoise stage -- a new LoRA-baked master's first load, hence 47 runs of 81. The
  plan declares those bytes (transient_load: the repack term) but the cursor filed them run-only. FIXED (generic):
  ModelLoader's load runs under StageAllocationScope(OffProgram) -- every model load inside any stage is off the
  traced program, counted `off_program` and filed PoolClass::Off, as the MOSS merge already was.
  AUDIT (f8f6a08a + 259b3207, sonnet): no critical/high. Verified: OffProgram is sticky and nests both ways, a load on
  a loader thread stays other_thread, planning replays never read the scope, no program-traced allocation is made
  inside ModelLoader::materialise (streamed blocks and projection slices are prefetch callbacks, not loads), the
  rollback runs under the scope. MEDIUM -- a load's temporaries are now visible only as off_program_peak_bytes, which
  nothing checks: an undeclared load transient would no longer show as a residual. ADDED to 9f (B)'s gate (below):
  OFF against its declared terms (transient_load, the merge term) per op, as KEPT against output_bytes. LOW -- the
  loop_stops tail scan ignored `input` and could see past a second own loop: FIXED (both, as match's own scan).
  LOW -- the LTX pass-count check's removal leaves a short tile list caught by the per-pass offset check only: kept.
  DEPLOYED to glucose 12-21 23:35 (78a9b463; plan_rules_check --only rebound PASSED first): the first four
  denoise_base runs run_only_peak 0.0 (was 56.2), off_program_peak 56.2 / off_program 40 (the UNet load's pack,
  where it belongs), skipped 0, loop_stops 0, conflicts 0, no failure. The LTX text encode's reading waits for its
  next job (LTX is a few an hour).
  READ (moss_dit_sample's skipped, 12-21 23:5x): ~352 a run in 70 runs of 100 on BOTH cards (not cuda0's alone: the
  first reading was two runs), all in template answers with folded sampler loops; a capture with the plan store off
  (logs/plan_traces_moss) showed traced runs skip 0. Where: in the sampler step body (body 7) of LATER passes the run
  goes from op 92/97 straight to op 104 -- the transformer blocks' loop entered with ZERO passes: MOSS's
  First-Block-Cache (moss_dit.cpp, fbcache.hpp) skips blocks 1..N once block 0's residual settles, announcing it as
  skip_blocks() (plan_repeat "blocks", 0 passes), and the cursor counts the planned blocks it passes as skipped. A
  data-dependent skip the plan holds the maximum for, walked exactly (the loop's own instances only, the cursor never
  misled): NOT (c5g)'s bait class. No change.
  READ (moss_vae_decode's run-only, op-named): in each tile pass of the decode (body 35, pass after pass) a 1.3-1.6 MB
  `aten::empty` is made and freed at once right after the upsample, no site taking it -- a bare at::empty from C++
  (no outer operator), so its op name names nothing. TOOL ADDED (c10' callers): with a trace directory set, the run
  trace writes each execution-pool allocation's native return addresses as `c module+offset ...` (backtrace +
  dladdr, only then), and tools/testset/plan_paths/run_trace_callers.py resolves the unmatched ones with addr2line
  (-f -C) and prints them by caller chain (the first frames outside the allocator and the dispatcher). The rollback
  removes `c` lines with its own. NEXT: a capture read with it -- moss_vae_decode, moss_text_encode, the H3 ops.
  AUDIT (2de8c2d0, sonnet): no critical/high. LOW -- ::dladdr (and backtrace's first call, which loads its unwinder)
  take the loader's lock while the arena's mu_ is held: a dlopen on another thread whose library allocates through
  the arena could deadlock (capture boots only). FIXED: only ::backtrace under the lock, raw addresses; primed once
  at startup when a trace directory is set; module+offset made when the file is written, outside the lock, each
  address resolved once. LOW (script) -- `--build DIR` form ignored, a return address resolved as itself, a missing
  addr2line, unresolved modules crowding out the frames: FIXED (argparse, address - 1 for every return address,
  a clear exit, unresolved frames left out).
  AUDIT (a6e2d1ad, sonnet): no critical/high. Is ::backtrace itself loader-lock free? On this host YES: glibc 2.43 /
  gcc 16 -- libgcc's _Unwind_Find_FDE uses _dl_find_object (lock-free, glibc >= 2.35, GCC >= 12) and only falls back
  to dl_iterate_phdr (dl_load_write_lock) for an address in no loaded object (JIT / anonymous code: the chain ends
  there anyway); ::dladdr, which takes the loader lock, now runs only after mu_. The file write is after the lock on
  every path (both retire_execution_pool_ callers). LOW (script) -- frame 0 not decremented, a walk per module and a
  silent first match: FIXED (every frame less one; one directory walk; several matches noted, a binary newer than
  the trace warned). LOW -- a comment naming a function that does not exist: fixed. A throw mid-write leaves a file
  without its `E` line: unreachable with this writer's own lines; the reader takes the last `T` block.
  FIRST READS (capture 11, 12-22 00:0x; capture 12, 00:45): LTX text encode run_only 0 on the fixed build (was
  1,117 MiB median) and denoise_base 0 in 63 of 63 -- both confirmed. The caller lines: 16 frames ended inside the
  allocator and the dispatcher (raised to 48); then names came back wrong (WeightDiskCache::entries inside a text
  encode) -- foxburrowd is a fixed-address executable (ET_EXEC, `file`: "LSB executable"), whose addresses
  addr2line takes as they are, while the resolver wrote them less the object's base as for a shared object.
  FIXED: an ET_EXEC object's frames written as addresses (the ELF header at dli_fbase read for its type).
  READ BY CALLER (capture 13, 12-22 01:03-01:18): moss_vae_decode's run-only -- 608 a decode, up to 9 MiB -- all from
  `upsample_rows` (flux2_vae.cpp, the row-streamed decoder): per strip, after the upsample's output, an `aten::empty`
  of a QUARTER its size made and freed at once, before the conv's own contiguous copy (matched). It is the source
  rows' copy INSIDE the CUDA nearest-upsample kernel: PyTorch aten/src/ATen/native/cuda/UpSampleNearest2d.cu
  (main), upsample_nearest2d_out_cuda_template -- channels-last path `input_.contiguous(ChannelsLast)` when the
  input suggests channels-last, 4+ channels and a channels-last output; else `Tensor input = input_.contiguous();`
  (and a non-contiguous output's temporary + copy back). A strip narrowed along H of an NCHW tensor is not
  contiguous: copied there; the Meta kernel copies nothing, so the plan never held it. FIXED (generic, every
  caller): fb::interpolate's nearest path makes that same decision itself, on both sides -- the plan traces the
  copy, the card's kernel then finds its input dense. To check by the same reading: bilinear / bicubic (bicubic's
  CUDA forward copies nothing: read for (c10)); the output side (a non-contiguous `out` never passed here).
  moss_text_encode's residual: allocations made in MossPipeline::stage_text_encode itself (mm, mul, add,
  empty_strided: 1-8 MiB) with 2 loop_stops a run -- read next.
  READ (moss_text_encode, the plan-store-off capture's traced plan beside its run): the plan's embedding was an
  IMITATION on Meta (Qwen35TextEncoderImpl::embed: five allocations -- int8 rows, scales, fp32 "wide", fp32
  "rotated", the output) while the card gathered the rows on the host, uploaded rows and scales and ran
  int8cr::dequantize_weight (to(float), mul, the Hadamard mm, to(dtype)): other kinds, another order, the uploads
  program allocations, and the packed context unmatched before the first match. dequantize_weight read its sizes as
  a weight's (fb::weight_sizes) -- a gathered embedding's row count is a symbol, so the plan could not run it.
  FIXED (one path): dequantize_weight reads its sizes as traced code does (fb::dim / fb::reshape -- constants for a
  weight, unchanged); embed gathers the rows on the host on BOTH sides and declares rows and scales as the stage's
  inputs (fb::prepared_input: meta_input at the token count / the run's arriving input), then the same
  dequantisation; the MOSS planning replay gives its shape text encoder the prepared embedding table
  (set_embedding_source, an aliasing pointer on the master). The imitation removed.
  AUDIT (10c6dee9, sonnet) -- caught BEFORE any build: CRITICAL -- `K / Dim` (no Dim division) would not compile:
  plan::floordiv. MEDIUM -- a channels-last input of < 4 channels would have been passed NCHW, changing its output's
  format: now passed as it is (no caller makes one). MEDIUM -- the copy decision read real strides
  (t.contiguous()): now fb::is_contiguous, guarded in a trace (a strip's density can depend on a size). LOW -- the
  two inputs' arrival order rested on argument evaluation order: named statements, rows then scales. Verified: the
  only Meta caller of the text encode (the replay at ~2682) sets the embedding source; prepare / measure paths never
  encode; scales [V] / [V,1] both handled; dequantize_weight's card behaviour unchanged (fb::reshape = reshape).
  RE-AUDIT (08fa033e / 064bf010, sonnet): no critical/high; every changed file read to compile (and BUILT: exit 0,
  plan_rules_check --only rebound PASSED). LOW -- the channels-last-under-4-channels case passes unmodelled: now
  said, a trace that meets it fails (no caller makes one).
  DEPLOYED to glucose 12-22 01:32 (8826499d): moss_vae_decode run_only_peak 0.0 in every run (was 16 MiB median),
  moss_text_encode 0.0 (one first run 0.5 with 2 loop_stops), its rows and scales arriving as inputs (inputs 4 a
  run: two prompts), conflicts 0, no failure. ONE DEFECT (P3: any discard): `template discarded ... no template:
  operator aten::kron has no shape rule` on moss_text_encode -- the embedding's dequantisation now runs in the
  traced plan, and int8cr::hadamard_regular built its constant Hadamard matrix there on its first use (at::kron).
  FIXED: the matrix is made under PlanTracePause + MetaAllocationTracePause (a constant: no stage's trace or pool)
  and StageAllocationScope(OffProgram) on the card (its one-time build inside a stage is not the program). The
  discarded key's exact-only mark is in the old build's store (a new build id: a new store).
  AUDIT (19e1bc64, sonnet): the Meta fix verified (a paused-made constant operand: constant layout, no R2, kron
  unseen). MEDIUM (pre-existing, likelier now that the text stage builds it) -- the card's cached matrix was
  published with its kron / division kernels still queued on the building lane's stream: another lane's matmul
  could read it half-written. FIXED: the values made on the host, uploaded, the upload's stream synchronised before
  the cache holds it. LOW -- the device copy stays in the pool or band of the stage that first asked, for the
  process: one 256 KiB block a card, bounded, now said where it is made (no persistent-constant lifetime exists;
  a per-call upload instead would cost the MOSS bake hundreds of copies).
  AUDIT (ce6cdf02, sonnet): the publication verified (transfer_prepared_tensor copies on the caller's current stream
  through the pinned ring; synchronising that stream covers every chunk). MEDIUM -- it waited for the lane's whole
  queue under the cache's global lock (once a card): FIXED, an event recorded behind the copy, only it waited for.
  LOW -- a first build during a graph capture throws (an upload refuses capture): loud, and no capture-time first
  call exists (callers: the text embedding, the bake's rotate_rows, both before any capture).
  DEPLOYED to glucose 12-22 01:43 (ce6cdf02) and 01:5x (75495ecd): moss_text_encode and moss_vae_decode run_only 0.0
  in every run, loop_stops 0, conflicts 0; 0 discards, 0 failures. (c10') STANDING after tonight (12-21 20:00 ->
  12-22 01:50), run-only peaks by op: rrdb 138 -> 0, denoise_base 56.2 -> 0 (an off-program load), denoise_hires
  112.5 -> 0, ltx_text_encode 1,117 -> 0, moss_vae_decode 16 -> 0, moss_text_encode 7.4 -> 0; open: h3_text_encode
  (73.6 in one run), h3_dit_sample (~5, 1 loop stop), h3_image_encode (~3.5) -- H3 runs a few an hour: read with
  the caller lines at the next capture. Glucose now holds one boot (no capture) so P3's items can be read.
NEXT for 9f (B): the residuals above, largest first (rrdb, denoise_hires, denoise_base's varying keys), each read
to the allocation the plan neither places nor declares; KEPT against output_bytes per op (an excess undeclared).
ALSO for 9f (B)'s gate: OFF (off_program_peak_bytes) against the plan's declared off-program terms per op
(transient_load, the MOSS merge term) -- since 259b3207 a model load's temporaries are counted there, not run-only.
**9f (B) GATE DESIGN, REFINED (12-22 02:0x, from the readings and the code):**
- THE UNIT OF PROOF IS THE VARIANT, NOT THE KEPT KEY. The kept key is the answer's memo key (exact bindings) + card +
  simulation; the readings show almost one run per key (moss_dit_sample 47 keys / 48 runs, denoise_base 25 / 66,
  vae_decode 40 / 115): a per-key gate of N runs would prove almost nothing. What the shadow proves is that runs
  follow the PROGRAM -- a variant's (a template's) program, whose offsets are a pure function of it and the bindings
  (plan_offsets) -- so a variant is proven by its keys' runs together, per card class (the program and its
  library choices are per card). The kept key stays the region's cache key; the proof moves to the variant.
- NO OVERLAP IS POSSIBLE WHEN SERVING: the arena checks every matched range against the region's live ranges before
  serving it (cuda_arena.cpp region branch: `met(r.live, ...)` / past the region's end -> the pool serves it, a
  conflict counted). A defective served run therefore costs MEMORY (region and pool at once: 9f(A)'s overdraft),
  never correctness; admission funding the residual bound and the arena's overdraft ladder (PlanOverdraft) bound it,
  and the variant is revoked to shadow at its first defect.
- THE PROOF IS STORED, NEVER MEMORY-ONLY (owner rule): beside its variant in the plan store (a new build id is a new
  store: new code re-proves), so a restart neither forgets a proof nor re-serves a revoked variant.
- N, FROM THE DATA (no chosen constant): a defect is a rare event (c5g: 1 denoise run in ~80, before its cause was
  fixed); with n clean runs and none defective the one-sided 95% upper bound on the per-run defect rate is 3/n (the
  "rule of three", Hanley & Lippman-Hand, JAMA 1983; Jovanovic & Levy, The American Statistician 1997). The
  consequence of a defect is bounded memory, already funded by the residual bound, so the gate's purpose is to keep
  revocations rare, not to rule defects out: the rule-of-three bound at the variant's own run count is reported
  with the proof, and N is set where a revocation costs less than the region's saving -- to be computed from the
  pool-vs-region bytes per op (READING 6: -24..-42%) at implementation, not guessed.
- ORDER OF IMPLEMENTATION: (1) the variant's proof record (runs, defective, the residual's max) persisted in the
  store, written at each region retirement through the kept key's variant; (2) GET /plan serves it per op; (3) the
  Region atom: admission evaluates the region at the answer for a proven variant (plan_offsets at the evaluation's
  bindings -- its 1-3 ms already paid at the stage's start, made once and kept) and charges region + the declared
  terms + the residual bound in place of the Pool atom; (4) the arena SERVES a proven variant's region (shadow off)
  and revokes on a defect (stored, said at warning); (5) OFF and KEPT against their declared terms per op (the gate
  above) before any of (3)-(4) reaches a card. Each step built and audited; glucose's P3 boot is held meanwhile
  (no deploy until P3's reading is taken).
  STEP (1)+(2) WRITTEN (12-22 02:3x): store::VariantProof {runs, defective, residual_max, revoked} on every variant
  (VariantState, StoredVariant, the key file's VariantRecord -- store format 10), persisted with the entry's state.
  A region's retirement puts its run in its RegionReport (template key, variant, defective as record_kept_run counts
  it, the residual run-only peak); the arena records it AFTER its lock with the report's line
  (log_region_reports_ -> plan::note_variant_run): the entry in memory by the variant's address, persisted; an entry
  forgotten in memory through its stored key, the variant by its body's digest -- the cache's locks and the store's
  reads never under the arena's. The offsets source and the cursor carry the template key (attach_stage_offsets).
  GET /plan per op: `proof` {variants, revoked, runs, defective, residual_max_mib}. Not deployed (P3's boot held).
  AUDIT (65b934f4, sonnet) -- the build confirmed its CRITICAL (exit 1): FIXED all. CRITICAL -- PlanOpStats' new
  members broke its positional initializer: moved to the struct's end. HIGH -- regions that walked no program (a
  merge's pool, a lost start: record_kept_run's own exclusion) counted as clean runs, inflating n: now only regions
  that matched. MEDIUM -- an entry forgotten and reloaded while the stage ran holds new variant objects: matched by
  the body's digest too, the store fallback only for an entry not loaded. MEDIUM x2 -- the fallback read every body
  on the retiring thread and raced the writer's queue: replaced by store::add_proof_run -- the run added to the
  key's queued state if one waits, else queued for the WRITER, which adds it to the key file alone (no body read);
  a state saved meanwhile carries the queued runs. MEDIUM -- missing initializers under -Werror (confirmed by the
  build): default member initializers. LOW -- the decoder accepted a revoked flag of any value and a verdict with
  no runs, untested: refused, and plan_rules_check's store form round-trips a proof and the three refusals.
  LOW (kept) -- a proof run rides its region report, flushed at the arena's next retirement; one key file write
  per region run (coalesced while the writer is busy). Rebuilt: exit 0.
  AUDIT (6d1ac121, sonnet): MEDIUM -- runs queued for a key not in memory were lost when the entry loaded the file
  before the writer applied them and later saved a state read without them (a lost DEFECTIVE run: no revocation):
  FIXED, store::load takes the key's queued runs into the state it returns and writes it again at once. MEDIUM -- a
  failed or lost region that matched nothing was dropped from the proof: counted again (only a clean empty region,
  a merge's pool, proves nothing). LOW -- the queue held one entry a run: coalesced per key and body into one proof
  delta. LOW -- a digest-less run dropped silently: said at debug. Kept: queued runs wait behind pending states
  (the writer is one thread; bounded per key now); a process exit before the writer's turn loses the queued runs
  (as any state not yet written); two processes sharing a store merge no proof runs between them (one process a
  store on every burrow).
  (Read before the audit returned:) one interleaving remained -- the writer takes a key's queued runs and, before
  its file write, a load reads the file without them and finds the queue empty: its state, saved, would overwrite
  the writer's runs. FIXED: a store mutex (proof_file_mu) held by load from its file read to its fold and by the
  writer from taking a key's runs to writing them, taken before the writer state's lock wherever both are held.
  AUDIT (2a830f75, sonnet; its HIGH is the interleaving proof_file_mu closed in 5401d618): MEDIUM -- note_variant_run
  saw no entry, then a load ran (finding no queue), then the run was queued and written to the file, and the loaded
  entry's next save overwrote it: FIXED, the "no entry -> queue" decision and the queueing held under the store's
  proof lock (store::proof_lock), so a load is wholly before (its entry seen) or wholly after (the run folded); the
  lock released before the entry's own is taken (a load holds the entry's, then the store's). An entry made but not
  yet loaded queues the run for its coming load. LOW -- a fold with no matching variant rewrote the file: only on a
  merge. LOW (kept) -- runs whose file write throws are dropped, said at warning (a retry would spin on a lasting
  failure).
  AUDIT (5401d618 + 136b862c, sonnet): the whole lock-order graph read (entry -> proof -> writer -> leaves; Cache::mu_
  never held taking an entry or the proof lock; the gc flock's waits acyclic): NO deadlock. MEDIUM -- one global
  proof mutex held across all of load (reads, decode, a blocking flock behind another process's sweep) stalled
  every key's load and every stage end's proof note: STRIPED by the key (64 stripes), so only one key's load,
  writer apply and decision serialise. LOW -- load read an older file over a newer state still queued for the
  writer (and, folding, saved it back over that state): a queued state is now load's answer. LOW -- runs for a key
  file a sweep removed were dropped unsaid: said at debug. NIT -- the stripes leaked as the writer's state is (a
  detached writer at exit).
  **STEPS (3)-(5) DESIGN (12-22 10:xx, read from the code before writing):**
  - THEY SHIP TOGETHER. Charging the region in admission (3) while the arena still runs it in shadow (the pool
    serving every allocation) would under-fund the stage by pool - region; serving it (4) without the charge would
    double-fund. And (5)'s gate must hold before either reaches a card. One change, one deploy.
  - ONE DECISION POINT, PER ANSWER, FROM THE STORED PROOF: every answer leaves plan_cache through one exit
    (finished(): a memo hit, a template answer, a trace's alike); there, for each plan whose source names a
    capturing simulation, `serve_proven` reads its variant's proof (the entry's VariantState, under its lock,
    copied) and decides. The memo then needs no invalidation on a proof's change -- a revocation takes effect at
    the very next answer, memo or not (a generation bump would also retire every memo answer of the key: rejected).
  - THE NUMBER OF RUNS, FROM THE ANSWER'S OWN NUMBERS (no constant): at the answer, P = the pool figure
    (workspace_reuse_bytes: the Pool atom), R = the region at these bindings (plan_offsets: the source's kept
    offsets, made now if not kept -- the stage's start then reuses them, 1-3 ms paid once), r = the proof's
    residual_max, K the declared kept bytes (output_bytes; added by audit f92557b8). The saving per served run
    S = P - (R + r + K); a served run that diverges costs at most the pool it
    falls back to beside the region, about P (9f(A)'s overdraft, bounded by the arena's reclaim ladder). With n
    clean runs and none defective, the per-run defect rate is below 3/n at 95% (the rule of three: Hanley &
    Lippman-Hand, JAMA 249(13) 1983; Jovanovic & Levy, Am. Stat. 51(2) 1997), so the expected overdraft per run is
    below 3P/n: serving pays when 3P/n < S, i.e. n >= ceil(3P / S). S <= 0: never served (the region saves nothing
    at these bindings). Each answer decides at its own P, R, r -- one variant may serve its large sizes first.
  - WHAT A SERVED ANSWER CARRIES: workspace_reuse_bytes = R + r + K (the other declared terms -- input copies, transient
    loads, library workspaces -- are already their own fields of workspace_bytes()); workspace_prewarm cleared
    (a prewarmed pool of the old figure would hold the bytes the region now saves); the source marked `serve`,
    its workspace_reuse_bytes the new figure (StageOffsetsRun's `changed` check compares the two).
  - THE ARENA SERVES IT: StageOffsetsRun offers the offsets with shadow = !source->serve (the arena's region branch,
    9.4's, which 9.6 put in shadow: a range met live or past the region's end goes to the pool, counted -- no
    overlap is possible). A served region's run is recorded as before (note_variant_run).
  - REVOCATION: a run of a SERVED region that is defective (a conflict, loss, held range or unplanned put-back --
    record_kept_run's count) or whose run-only peak passes r (the stage drew past its funding) sets the proof's
    `revoked`, persisted with the entry, said at warning once a variant; a revoked variant answers with the pool
    figure in shadow for the rest of the build (a new build id is a new store: re-proved).
  - (5) THE DECLARED TERMS, IN THE PROOF: a run is also defective when its off-program peak passes the plan's
    declared off-program terms (transient_load_bytes: model loads' temporaries, the MOSS merge's term) or its kept
    peak passes output_bytes (what the stage keeps past its program is its outputs): either is an allocation
    neither placed nor declared, which a served run would draw past its funding. So the gate (5) is the proof's
    own clause: a variant with such runs is never proven. The source carries the two declared terms for the check.
  WRITTEN f92557b8 (12-22 11:xx): StageOffsetsSource gains pool_bytes, declared_off_program / declared_kept,
  serve, residual, and offsets(as_run) (the kept-or-made offsets; an answer's ask says and counts nothing), the
  cursor its Terms; plan_cache's serve_proven at the end of finished() (after the request's finish: a plan it
  rewrote keeps no served figure), from a copied source (memo answers share theirs); gpu_runner offers shadow =
  !serve; the arena's retirement counts `served`, `overdrawn` (run-only past the funded residual) and
  `undeclared` (off-program past transient_load_bytes, kept past output_bytes: defective for the proof), and
  revokes on a served run's defect or overdraft (note_variant_run's `revoke`; store::add_run now the one proof
  rule, shared by the store's queue and the cache, merge_runs carrying `revoked`). GET /plan offsets.run gains
  served / overdrawn. FOUND WHILE WRITING: every place plans are combined after their answer (the embedder's
  forwards, the tagger's seat over grids, a training segment, a trace's plans with no evaluation) read
  workspace_reuse_bytes and then dropped the offsets -- a served figure there would under-fund a stage running on
  the pool: StageResourcePlan::drop_offsets(), the one way a plan gives up its offsets, restores the pool figure
  first; every such site calls it before reading the figure. Not deployed (glucose held).
  AUDIT f92557b8 (Sonnet, 12-22): CRITICAL -- the served figure R + r left out the KEPT instances (outputs kept to
  the stage's end are never region-placed: plan_offsets skips to_end rules; they are the pool's, Kept class, not in
  the residual): every served stage under-funded by up to its outputs (h3_vae_decode's 3.2 GiB of frames). FIXED
  12efc015: funded R + r + K, K = output_bytes (the proof's undeclared clause holds every run's kept peak within
  K), S and N on that figure. HIGH -- a served run whose region was refused (matched 0) never reached the proof:
  never revoked, overdrawing every run: FIXED, a served region always reports, and a refused region on a served run
  is defective. MEDIUM -- serve_proven MADE offsets (up to ~150 ms) on placement threads, and an answer's failed
  build cached a silent refusal: FIXED, it reads kept offsets only (Ask::Kept: nothing made, said or counted -- a
  first answer at new bindings runs in shadow and its stage makes them). MEDIUM -- no guard on the decision:
  FIXED (a throw leaves the answer in shadow, said). LOW -- a served source whose variant was discarded or whose
  kept offsets were trimmed before its stage started ran unfunded: FIXED, a served source holds its offsets and
  variant. LOW -- drop_offsets left the prewarm cleared: FIXED (the source keeps the answer's prewarm). LOW -- the
  tagger seat ranked served against pool figures: FIXED, a seat of several grids drops each grid's offsets before
  ranking (a one-grid seat keeps its own). LOW -- the revocation warning at every revoked run: once a variant (in
  memory). NIT -- the proof's and the kept set's defect rules differed: ONE rule (run_defective / run_undeclared,
  plan_offsets). NIT -- a merge's pool counted as a served run: only a region that walked, was refused, lost or
  failed. LOW (KEPT, recorded) -- the kept clause compares pool BLOCK bytes (a reused block may be up to the reuse
  ratio larger) with declared tensor bytes: conservative -- a variant whose kept blocks round past K is never
  proven, so never under-funded by the rounding; the deploy reading's `undeclared` count says whether it blocks
  serving. NIT (KEPT) -- a cancelled run counts clean toward n (its peaks only lower). Built 12efc015 (exit 0);
  plan_rules_check --only store PASSED.
  AUDIT 12efc015 (Sonnet, 12-22): no critical or high. MEDIUM -- a served run that walked the program but matched
  nothing (bindings whose sizes never line up) was neither a proof run nor revocable while it drew the whole pool:
  FIXED, a served region is a run when it walked ANY program allocation (placed, run-only, conflict, unplanned,
  refused) or was lost or failed. MEDIUM -- a one-grid tagger seat kept a served decision for the seat's life,
  where no revocation reaches: FIXED, StageResourcePlan::unserve() (the decision undone, the offsets kept for the
  shadow measurement), the seat never serves. MEDIUM -- r and K are LIVE peaks while the pool also holds freed,
  cached blocks (the pool figure P was the cache's high-water): a served run could hold more than R + r + K with
  no overdrawn seen: FIXED, `overdrawn` also reads the execution claim's own overdraft (VmmSpace::
  execution_overdraft: every span funded past the plan, cached ones too) -- any overdraft of a served run revokes.
  LOW -- drop_offsets restored the pool figure over a figure rewritten after the decision: guarded (only the served
  figure is given back). LOW -- the revocation warning under the entry's and the store's locks, and an unguarded
  log in the decision's catch: moved after the locks; guarded. NITs: stale comments (R + r) fixed here and in the
  code. LOW (KEPT, recorded above) -- the shadow kept peak in reused-block bytes (conservative).
  AUDIT 27d659d5 (Sonnet, 12-22): no critical or high. MEDIUM -- the claim's overdraft is cumulative over the
  execution and every kind: a MOSS merge's overdraft (before the sampler's region) revoked the sampler's variant:
  FIXED, each region notes the claim's overdraft when offered (and MOSS's next region when made) and counts only its
  growth while it ran. MEDIUM (PLAUSIBLE, a DEPLOY CHECK) -- shadow runs are funded the pool figure, so they cannot
  show whether a served run's real spans (cached blocks, 512-byte rounding beside live peaks) pass R + r + K: if
  served variants revoke at their first served runs (`served=1 overdrawn=1` lines, `[plan-proof] ... revoked`),
  the residual must be measured as HELD bytes (live + cached) per class, not live -- read at the deploy before any
  change (the region itself is one exact block; the run-only pool starts empty at the stage, so only growth-pattern
  caching adds). LOW -- a failed write after a revocation left it unsaid: FIXED (said; the write's failure said
  apart). LOW -- drop_offsets built a copy to discard: FIXED (one figure give-back, shared by unserve). NITs:
  comments (the kept set's measurement counts only matched regions; `proves`; drop_offsets' guard).
  AUDIT 6ce8d5e0 (Sonnet, 12-22; with an end-to-end read of steps 3-5: no under-funding or never-revoked path left
  beyond the deploy check above): MEDIUM -- a region released after its claim ended (a held one) or replaced (a
  requeued stage's owner id) read 0 or another claim's overdraft; LOW -- MOSS's old region released after its next
  began was charged the next one's growth; LOW -- the baseline at the offer counted model loads before the pool's
  first allocation: FIXED together, the claim's overdraft read twice under the arena's lock while the claim stands
  -- when a pool takes the region (its first execution allocation) and at the region's end (end_region_locked_) --
  the growth between is the region's, whenever it is released. LOW -- a non-std throw from the proof's write
  skipped the revocation's word, and an empty what() hid the failure: a flag and a catch-all. NIT: a stale
  duplicated comment removed.
  AUDIT 9ba19200 (Sonnet, 12-22): nothing above LOW (every region ended before its release; one take site; the lock
  order the existing one). LOW/NIT: the gap between MOSS's regions and the claim-release order now stated in the
  comment. 9f (B) STEPS (3)-(5) DONE in code; proven at the next allowed glucose deploy (the checks above).
- [x] **(c10) rrdb's residual, read (CLOSED 12-24 17:5x: the fix -- fp8_quant.cu scan_storage, order-free scans read any dense order -- holds: rrdb run_only_peak 0.0 on all 591 runs of the day's builds) (capture 6, 12-21 19:24-19:27, logs/plan_traces_rrdb, stage 35718577~15.0#5 on
  cuda:1: matched 635, run_only 5 = 4 kept to the end + 1, residual peak 26.5 MiB):** two allocations the cursor did
  not match: (i) #3, 5.2 MB (the host picture's upload in host_rgb_to_unit), made at the run's start and freed at its
  very end; (ii) one 20.8 MB ask right after site 987's match (the residual's peak: its 26.5 MiB block) while two
  earlier asks of that size matched. CORRECTION of a first reading the same hour: the trace DOES make the upload
  (host_rgb_to_unit on Meta allocates the picture with fb::empty, a program site of the upload's size), so (i) is not
  an unseen input; why the run's upload took no site -- and why (ii) none -- needs the plan TRACE of the job's own key
  (this job's plan was a template answer: no trace file written; a stored key of another shape numbers its sites
  otherwise). NEXT: a capture whose rrdb plan is TRACED (an exact build of the job's key), read site by site.
  CAPTURE 7 (12-21 19:30-20:30, the plan store off for one boot so plans TRACE: logs/plan_traces_rrdb2, 11
  sdxl_esrgan plan traces and their run traces). Stage 35718773~37.0#5 (cuda:1, 1024x576 -> 2048x1152 fp16, untiled):
  run 639 allocations, 634 matched, 5 not -- the input upload (#3, 3.5 MB) and four at the end. The plan's end (its
  trace's descriptors): `aten::to(Half)` (no allocation: the forward's output is Half), `aten::clamp` (14.1 MB, the
  [1,3,2048,1152] fp16 picture), the NaN flag (`aten::full`, 512 B), unit_to_bytes's `aten::mul` (14.1 MB) /
  round_ / clamp_ in place, and `aten::to(uint8)` (_to_copy into a channels-last empty_strided, 7.1 MB). The run's
  end: 14.1 MB (matched, site 984), 14.1 MB (NOT matched), the flag (matched, 987), 14.1, 14.1, 7.1 (not matched):
  the run makes one 14.1 MB copy more before the flag and one more before the bytes than the plan -- a CUDA-side copy
  the Meta trace does not make (a memory-format or dtype divergence: channels-last outputs from cuDNN where the Meta
  kernel's are contiguous, or the reverse, would make `.to` / `.contiguous` copy on one side only). The run trace
  names no op, so which call copies cannot be read from it.
- [x] **(c11) The run trace names its allocations' ops (CLOSED 12-24 17:5x: written, audited, and in use -- the `o` / `c` lines named E49(b)'s pad copy today) (from (c10)):** the plan trace names each allocation's maker
  (D descriptors); the run trace (`a<asked>/<bytes>` lines) does not, so a run-only allocation's op is guessed. FIX:
  the run trace records the innermost ATen operator active at each execution-pool allocation (the dispatcher's
  current op on the stage thread -- read how PlanTrace's operator stack learns it on Meta, and whether
  at::RecordFunction or a thread-local set by the same dispatch hook serves on CUDA at no cost when no trace dir is
  set). Research before writing; then (c10)(ii) and every future residual read op by op.
  READ AND WRITTEN (12-21 20:5x): the plan trace learns its operators from a thread-local at::RecordFunction
  callback (plan_trace.cpp: on_begin / on_end, RecordScope::FUNCTION) -- the same mechanism serves the run: an
  Arena::RunOpNamesScope (a member of the runner's StageOffsetsRun, so the stage thread's whole run) registers a
  thread-local callback ONLY when a run trace directory is set, keeping a stack of the operators' schema names; the
  run trace writes `o <op>` after each execution-pool allocation (its own line: plan_vs_run.py matches `a<n>/<n>`
  exactly, and readers skip lines they do not know). No directory: nothing registered, nothing paid.
  AUDIT (cf7a9204, sonnet): MEDIUM -- the allocation rollback (unnote_run_allocation_locked_, a lane_live_ insert
  failing) recognised `a` alone or `a` + `m` as the allocation's lines; with `o` between them it left them all and
  the trace showed an allocation the run never made: FIXED, it removes its line and every `o` / `m` after it while
  it is the pool's last allocation. LOW -- a name that could not be pushed left the end's pop to take the caller's:
  FIXED, the stack is cleared then (names stop for the stage, never misattributed). LOW -- the scope's count was
  gated on the directory at both ends: FIXED, remembered (`counted_`). NIT -- the name storage's lifetime said
  exactly (schema names stable; a string scope's valid while its RecordFunction lives, read only inside it).
  FIRST USE -- (c10) READ (capture 8, 12-21 20:44, logs/plan_traces_rrdb3, stage 35720898~37.0#5 cuda:1, 848x1024
  -> 1696x2048 fp16 untiled, then bicubic to 1280x1536, bytes out; run_only=5 to_end=4 run_only_peak 26.5 MiB):
  - #3 `o aten::div` (5.2 MB) and the bicubic, mul and uint8 allocations at the end: the program's own sites KEPT TO
    THE STAGE'S END (`unit` lives in upscale_picture's frame to its return; the picture returned) -- match() gives
    them to the pool by design (a region never outlives its stage), filed Kept. NOT defects. The counter
    `run_only` ("allocations of a run with offsets served from the pool", plan_offsets.hpp) counts them as well;
    the residual measure is `run_only_peak_bytes` (PoolClass::RunOnly blocks only), which does not.
  - the ONE true run-only allocation: `o aten::empty`, 20.8 MB, made and freed right after the non-finite flag:
    fp8::nan_flag_first's `t.contiguous()` on the forward's CHANNELS-LAST output (the run's check only: the plan's
    trace runs no check, `if (run)`). Confirmed in the source that the CUDA bicubic never copies (PyTorch
    aten/src/ATen/native/cuda/UpSampleBicubic2d.cu upsample_bicubic2d_out_cuda_template: accessors only; the meta
    function sets the output's format from native::upsample::output_memory_format(input)). The check reads no
    element's position (atomicMin of the tensor's slot) -- the copy was never needed.
  FIXED (fp8_quant.cu `scan_storage`): every order-free whole-tensor scan -- nan_flag_first (fp16/bf16/fp32 and
  e4m3), the non-finite count, amax_into, count_poison_fp16, amax_fp8_into (all five kernels index i < n linearly)
  -- reads a tensor dense in ANY order as its storage holds it (fb::is_non_overlapping_and_dense, a traced layout
  decision); only another layout is copied. The quantise / decode copies stay: their outputs take the input's
  element order. Expected: rrdb's run_only_peak -> 0 (its 138 MiB 9f(B) residual was this copy at the largest
  pictures), and the same in every op that checks a channels-last output.
  AUDIT (40d218db, sonnet): MEDIUM -- the SDXL VAE decode's Meta branch MIMICKED the old copy (`image.contiguous()`
  beside a comment "nan_flag_first normalizes its input"): with the copy gone the plan declared an image the run no
  longer makes. FIXED at the root: nan_flag_first runs on Meta too, making there exactly what the card makes (the
  copy only of a tensor not dense in any order) and launching nothing; the VAE decode and the upscale call it on
  both sides and read the flag on the card only -- no caller mimics it. LOW (aliasing: a dense input is now read
  in place) -- verified no caller lets the tensor go before the kernel; NIT blank line fixed. No other order-free
  scan fed by a copy in src/*.cu (nvfp4 blockamax, fused_norm and anima_fused are row-structured).
  AUDIT (5fe3216f, sonnet): CRITICAL -- nan_flag_first's first line read fb::launch_numel(t), which REFUSES a Meta
  tensor (E12: a launch's geometry never reaches a template): every VAE decode and upscale trace would have thrown.
  Caught before any build finished (the capture's build was stopped). FIXED: emptiness is read as traced code reads
  it, fb::numel(t) == 0 (ltx_pipeline's check does the same), so plan and run take one branch; launch_numel only
  after the Meta return. LOW -- pipeline.cpp's four checks still skipped Meta (text conditioning, the conditioning
  sweep, the weighted-guidance pair, the final latent): converted to the both-sides pattern (the guidance pair's
  second check runs on the card only when the first is clean; on Meta both are made, the plan holding the possible).
  The no_init_layers.hpp checks stay card-only: a debug trace armed at runtime (fp8 nan_trace), no plan's program.
  AUDIT (83386acb, sonnet): no critical/high/medium. LOW -- would `fb::numel(t) == 0` add a guard to every traced
  check? Read: ExprPool::prove (plan_expr.cpp) decides a comparison by the operands' ranges, and a symbol's range
  excludes 0 and 1 (S3), so a product of sizes is provably non-zero: no guard (a constant shape none either). NITs:
  the sweep's fill_ after the last read is one 1-element launch more (kept: it keeps each check's seed in one place);
  video_encoder / image_ops / pipeline:2330 call the check and read unconditionally, never on Meta (pre-existing,
  untraced paths) -- unchanged.
- [x] **E30** (CLOSED 12-24 16:3x: 0 discards on ltx_dit_sample over the day (148 runs, every reading)) (FOUND 12-20 13:13 by the P3 reading, glucose, daemon 6cf3587f) **Two discards: ltx_dit_sample at
  720x1080, 73 frames, on both cards (13:08:15): "variant limit: variant 9 (the limit is 8)".** The key's nine
  variants split on: (a) `operator attention makes 4 workspaces at this geometry, 2 at the trace` and the reverse;
  (b) `operator nvfp4_linear makes 1 workspaces at this geometry, 0 at the trace` and the reverse; (c) a guard at
  ltx_dit.cpp:223 (Sage FP8 attention from 4096 query tokens, `kSageMinTokens`) and one at foxburrowd+0x106ce6b;
  (d) `loop ltx_feed_forward_tokens runs 1 passes; its bodies serve 2` (feed_forward_by_tokens slices from 8192
  tokens); (e) a guard at rule aten::view. A short clip sits near every threshold, so the splits multiply.
  **Cause of (a) and (b): a zero-byte workspace was left out of its operator use's list** (PlanTrace::note_workspace
  explained it as a constant 0; the evaluation counted only nonzero workspaces). The NVFP4 GEMM's one workspace is
  0 bytes at some m, n, k (CUTLASS needs none), and Flash's split-KV accumulators exist only with two or more splits
  (flash_allocations: the 0.85-of-best occupancy rule picks splits from the batch x heads x query blocks against
  2 x SMs, so a short clip is split and a long one is not). The same operator with the same kernel choice then
  had a list of a different length, so every such pair was a different variant. Neither is a kernel choice
  that changes anything but those buffers' bytes, so they are one template's sites whose bytes the evaluation reads.
  **FIX (written 12-20):** note_workspace keeps a zero-byte workspace inside an open use as a workspace atom in its
  place (a zero-byte one outside a use is still a constant 0); the evaluation reads every workspace of the prepared
  list, zero ones included; flash_allocations always lists the two split-KV buffers (0 bytes with one split); the
  attention plan's storage list keeps zero-byte entries (entry 2, simulated_attention); efficient attention's
  prepared list always has its accumulator (0 bytes when the kernel writes the output directly), as its Meta
  execution always makes it. A 0-byte site costs nothing in the replay (PoolSimulation::allocate: no pool change,
  charged 0), as the explained-zero allocations it replaces did. Swept: every registered operator kind
  (convolution, topk, work, reduction, sage, attention, nvfp4_linear). Topk's list changes length only with its
  multiblock choice and reduction's with its sub-iterator count; those are algorithm choices, so a split there
  is right (they are not E30's zero-byte case).
  **Left after the fix, (c)-(e):** real branches (Sage below/above 4096 tokens, the feed-forward whole or sliced,
  a view's legality). At most 2 x 2 x the view guard's sides, inside the limit of 8. **To prove on the build:** a
  targeted LTX set of short clips across both thresholds (49, 73, 97 frames at 512x384, 720x400, 720x1080) shows 0
  discards and no workspace-count split reasons.
  **Audit (12-20, 06374347): no critical or high.** MEDIUM fixed: entry 2's storage list (prepare_attention, the
  hand-written plans' simulated_attention) still listed the efficient accumulator only when the kernel needs it;
  now always, 0 bytes otherwise. LOW fixed: the grouped K/V expansions were listed only when heads != kv_heads,
  geometry rather than a choice or flag; now always two entries, 0 bytes with equal counts. LOW checked, no
  trigger: a workspace made while the trace is paused inside an open use is not noted while the prepared list
  has it; no path pauses inside a use (ResourceLiveness, the Meta scope, reduction, topk, convolution, attention
  all run unpaused), and such a mismatch would show as a workspace-count split reason on every geometry, never a
  wrong plan. Stale design text (Build progress, audit 2) reconciled.
  **Audit 2 (12-20, 649eb231): no critical, high or medium.** Every conditional reserve left in prepare_attention
  follows a flag (dtype, causal, mask, boolean mask, gqa, deterministic, query tile) or the backend (the choice);
  normalize_inputs is constant there. LOW checked: entry 2's Math invocation count still counts the grouped
  expansions only when heads != kv_heads, but the evaluation reads invocations as a value
  (plan_template.cpp 2521-2552, the uses' part replaced by the evaluated uses'), never compares it: no split.

- [x] **E29** (FOUND 12-20 11:22 by the prod monitor (CLOSED 12-24 15:4x: 0 edge-granule refusals in a day of glucose logs (its rate was two a day)), glucose, daemon 6cf3587f) **A cold MOSS text-encoder load
  failed on cuda:1 (the 5080) with a budget refusal in the weights lifetime; the job retried and finished 25 s
  later.** Evidence (logs/foxburrowd.log 324956-324990): job 35670770 attempt 7664, moss_text_encode planned
  weights 3,909,091,328 B (3728 MiB, one granule rounding of 3727.5 MiB of tensors); admission evicted LTX-Connector
  ("reserve evict ... covered=3952 MiB need=3952 MiB ... committed=15078 budget=15078"); during the per-layer
  stream load (`Qwen3ModelImpl::materialize_diffusion_layers`, one span per tensor) a first 24 MiB ask needed a
  reclaim (11:00:49.363: 1 tenant evicted, 32 MiB settled), and a later 24 MiB ask (a Qwen3 MLP int8 weight, 2560 x
  9728 B = 23.75 MiB) was refused: `funding the span and its edge granules passes the budget`, budget 15078 MiB,
  committed 15078 MiB (idle 268 MiB), external 0, with weights used 3,905,494,528 B, 3.4 MiB under the plan. So the
  stage was inside its plan; what passed the budget is `execution_held_locked_`'s durable granule floor
  (`funded_granule_bytes_[durable]`, vmm_space.cpp 2527-2535), which counts every driver granule a durable span
  touches. A load of 300+ separate tensor spans into a durable band whose free VA is fragmented by other resident
  models touches more granules than ceil(bytes / granule): each span whose ends land in granules no other live
  span shares costs up to two edge granules. The plan and the admission forecast bytes rounded once; the physical
  cost is the granule floor. The only such refusal in 11 h (12,374 stage runs; `grep REFUSED` shows no other
  execution-plan refusal), and the first since E21/E22 closed.
  Not yet proven: the standing refusal's own breakdown (funded durable/workspace, granule durable/workspace,
  unspent claims) was not logged, because every ask in the ladder runs quiet and cuda_allocator.cpp 482 prints only
  the summary. SECOND READING 12-20 13:52:13 (prod monitor, glucose cuda:1, same daemon; this path was not quiet, so
  its breakdown was logged): job 35675530 attempt 10136, ltx_text_encode (streamed, planned weights 9,326,034,944 B),
  a 48,169,984 B durable ask refused, `funding the span and its edge granules passes the budget`: held
  15,848,177,664, budget 15,808,331,776 (39.8 MB over); funded durable 14,491,886,592 vs granule durable
  14,539,554,816 (floor 47,668,224 B = 22.7 granules over funded bytes, band-wide, every resident plus this load);
  funded workspace 1,288,096,768 vs granule 1,289,748,480 (1.6 MB); unspent claims 21,380,608 (one claim). Funded
  bytes plus unspent claims (15,801,363,968) were inside the budget; the durable granule floor alone passed it.
  The stage recovered in place (execution-fit 13:52:13.218: peak 9,323,345,408 inside its plan) and the job
  finished (rtt 13.8 s). Both refusals: cuda:1, a per-tensor durable load (MOSS Qwen3, LTX text encoder) into a
  band at its budget. The breakdown is band-wide, so it does not yet say how much of the 47.7 MB this load's own
  spans added; part (2)'s design needs that split (per-owner edge granules) and is written from it.
  **Work:** (1) DONE (written 12-20): every execution refusal, quiet or not, is recorded per thread
  with what held was made of at that moment (`refuse_execution_locked_`: held, budget, funded durable/workspace,
  external, granule durable/workspace, unspent claims, claims, failed releases; the edge-granule refusal records
  it before refunding the span, so the figures include the span that passed the budget), and
  `VmmSpace::last_refusal_cause()` returns the cause with that breakdown, so the ladder's standing refusal line
  and the job's error both carry it. The job's error no longer says the stage exceeded its plan when the stage
  was inside it: "stage allocation refused by the execution plan on device N (requested B bytes) after reclaim:
  <cause and breakdown>" (run_testset.py's failure pattern follows); (1b) READ 12-20 14:xx: the MOSS text encoder's
  layers are materialised one tensor at a time under Lifetime::Weights (qwen3_encoder.cpp
  `materialize_diffusion_layers` -> `stream_load_qwen_layer`), each its own durable span from `va_take_locked_`;
  GET /api/v1/vram/map shows the durable band in many live/unmapped runs on each card. Which part of the floor
  passed the budget (this load's own edge granules, or the band's granule floor over every resident model) the
  code cannot say and the live map does not carry (it shows committed and idle, not funded bytes against
  funded granules per band). The figures are what (1) records; the root cause is decided from them, and part
  (2) is designed from the cause, not guessed; (1) AUDITED 12-20 (80199460): no critical or high; fixed in ec1f8bc7:
  `last_refusal_cause()` is noexcept (falls back to the bare cause, so the PlanOverdraft throw and raw_alloc's null
  return are never replaced by bad_alloc), and fund_span_locked_ records an unmeasured cause only on its own
  failures (a funded span no longer wipes the measured record); kept: the claims walk on every refusal (one claim
  per stage on the card), commented; ErrorReason::PlanOverdraft's comment names both causes; AUDIT 2 (ec1f8bc7): no critical or high; LOW fixed (older than
  E29, found by it): fund_span_locked_ could throw after the charge (the owner's key copied for
  note_usage_peak_locked_), and its catch returned "not recorded" with the span still charged, held inflated
  until teardown; now the key, the usage row and the record's insertion come before the charge and nothing after
  it throws; AUDIT 3 (dec0ffcf): no critical, high or medium; LOW fixed: the try now ends before the charge (the
  structure enforces "nothing after the charge throws", not a comment), and a usage row made for a span that was
  not inserted is erased with it (try_emplace); AUDIT 4 (12d47dd4): LOW fixed: the row is erased on a throw too
  (the record's insertion out of host memory), not only when the span was not inserted (9d80ef72, audited: no
  findings); PlanOverdraft's comment is one trailing line that points to
  last_refusal_cause for the cause (past its plan, held past the budget, no claim, a span not recorded; an
  abandoned card is CardContextDead before it gets there); (2) research and design how a weight load's granule cost enters its plan and
  its admission (candidates: the load takes one contiguous VA run for the whole model, so its cost is ceil(bytes)
  plus at most two edge granules, which the plan states; or admission forecasts the granule floor the load will
  reach from the band's free runs); (3) a targeted test that loads a many-tensor model into a fragmented durable
  band at the budget's edge. Fixed before the next build.
  **(2) RESEARCH (12-21 15:4x).** Recurrence: none in today's 40 glucose boot logs (`edge granules passes the
  budget`); the two of 12-20 both on cuda:1 (16 GiB) at its budget edge, both recovered by the job's retry. THE
  MECHANISM EXISTS (owner rule #2: extend, do not write a sibling): `begin_weight_fill` (module_load.hpp) reserves
  ONE contiguous weight slot for a whole model and every per-tensor allocation under it bumps inside the slot
  (Arena::plan_fill / t_filling_key, cuda_arena.cpp) -- one span, so the granule cost is ceil(bytes) + at most two
  edge granules, not two per tensor. Its users: the H3 DiT, H3 text and VAEs (declared `resident_load_layouts`), the
  LTX DiT, SDXL's components (module_load.hpp's layout path). NOT under a slot: `restore_module_from_host`
  (weights.hpp: one at::empty_strided per tensor) -- the shared device load of MOSS's DiT and VAE, Anima, the
  embedders, the upscalers, the bg-remover, every kind whose LoadRecipe restores a host master -- and the two
  per-tensor loaders of E29's refusals: MOSS's Qwen3 text encoder (qwen3_encoder.cpp
  materialize_diffusion_layers -> stream_load_qwen_layer) and the LTX text encoder. So E29 is the general case
  (every resident load outside the slot path pays per-tensor edge granules in a fragmented durable band), its two
  sightings the largest per-tensor loads on the smallest card.
  CONSTRAINTS the slot path carries, each from a past corruption, which the extension must keep: a slot is keyed
  by LAYOUT and is a residency tenancy (refill of the same tenant reuses it; another tenant's occupant is evicted
  through its unload hook, which may decline); ONE filler per key at a time (two lanes filling one layout would
  interleave bump cursors: refused, the second falls to the band); never under Lifetime::Ring (a streamed block's
  window must not get a fixed home: the Z-Image NaN incident); never for an unnamed tenant (a reaped anonymous slot
  under live weights: the black-VAE incident).
  **DECISION (to write next):** restore_module_from_host's device load runs under the model's weight fill when its
  caller is a component load (a named WeightTenantScope, Lifetime::Weights, not Ring) -- the fill keyed by the
  module's layout (module_layout(m, dtype), the key the SDXL path already uses) and sized by the bindings' aligned
  bytes; the two per-tensor text-encoder loaders open the same fill around their layer walk, sized by their planned
  weights. A refused fill (busy key, unnamed tenant, no span) falls to the band exactly as today (counted, said).
  Open before writing: the include order (weights.hpp sits below module_load.hpp: the fill belongs in the
  LoadRecipe's restore step, model_loader.hpp, not in weights.hpp), and whether any restore_module_from_host caller
  restores a SECOND live instance of one layout under another tenant (a per-lane private copy) -- the slot would
  evict the first; read every caller before the change. (3) then: the targeted test (a many-tensor load into a
  fragmented durable band at the budget's edge, on cuda:1).
  **(2) WRITTEN (12-21 16:2x).** Read first: every component load runs in ModelLoader::load (model_loader.hpp) under
  Lifetime::Weights and a tenant naming the payload and, for a private copy, the lane -- two live copies never
  share a tenant, so a slot keyed by the tenant (weight_fill_key) can never evict a live sibling. Not a loader-wide
  fill: families open their own inside the loader (H3 DiT/text/VAEs, SDXL's layout slots), and a second
  begin_fill on a thread clears the thread's fill at its end_fill, leaving the outer key's filler count set for
  good (every later fill of that model refused). So: (a) begin_weight_fill is nesting-safe -- a fill opened while
  this thread fills one joins it (inert guard; its tensors bump the open slot, the rest overflowing to the band);
  Arena::filling_on_this_thread; (b) restore_module_into_slot (module_load.hpp): restore_module_from_host inside
  begin_weight_fill(tenant key, module_layout bytes) when the device is CUDA, the lifetime Weights, the tenant
  named, no ring or fill open -- else the plain restore (a Meta replay, a family's own slot); used at every device
  restore: the loader's default pour, MOSS's text / DiT / VAE cold loads, Anima's DiT / VAE, the tagger; (c) the
  MOSS/Anima Qwen3 text cold load (diffusion_text_model.cpp) fills one slot for its resident tensors (the whole
  master; the embedding and norm when the layers stream); (d) the LTX text load (ltx_text.cpp) one slot sized by
  the stage plan's resident weights; (e) Arena::allocate bumps a slot for Lifetime::Weights only (it did for Ring
  too: a Ring allocation inside an open fill would have taken a fixed home -- the Z-Image NaN class).
  RISK, read on the build: these loads become slot tenancies (the residency system's, as SDXL's and H3's are:
  unpinned slots kept for refill, reaped under pressure) -- watch `[fb-slot]` warnings, refusals, load times,
  NaN/finite-check failures and admission on glucose's first loads of each kind; then (3).
  **AUDIT (c252093e, sonnet) -- NOT DEPLOYED ON IT; fixed first:** HIGH F1 -- a load that throws after its slot is
  committed (a validate throw, a band-overflow refusal, a cold load's master check, merge_dit after the restore)
  left the slot occupied, named, never pinned and with no residency row: reaped by nothing (reap skips occupied,
  make_room takes rows, a non-owner eviction vetoes fresh-unpinned), and every reload of the tenant refused it ("a
  LIVE copy") -- multi-GB leaked to the restart. Not new in kind (SDXL/H3 slots had it) but this routes every
  component load through slots. FIXED: commit_fill records each slot it commits on the thread (base, generation:
  Arena::fill_record_*); ModelLoader::load arms a rollback before step 5 (declared before the module, so it runs
  after the module's tensors are gone) that, when the load unwinds before its residency row is registered, releases
  EXACTLY the slots this load committed through evict_tenant_exact (never "the tenant's": a live copy's slot of the
  same tenant stays) -- closing the class for SDXL's and H3's slots too. MEDIUM F2 -- sized by module_layout (the
  spec dtype) where the restore allocates the SOURCE dtype: FIXED, restore_slot_bytes sums the bound sources'
  aligned bytes. MEDIUM F3 -- Gemma's Ada (no fp4 tensor cores) branch made its packed copies and dequant scratch
  under Weights, spending the slot's forward-only cursor on freed temporaries: FIXED, scratch under Transient, the
  weight made under Weights and written from it. MEDIUM F4 -- "no contiguous span after make_room" and the busy
  key logged at debug: FIXED, info, rate-limited (never silent). LOW F5 -- a nested fill joins any open one: kept,
  and a different tenant's nesting is now said at error. LOW F6 -- the Qwen3 slot's unaligned size: FIXED (aligned
  slack per tensor); its comment corrected. LOW F7 (per-tenant keys: freed slots reused by the same tenant only,
  reaped under pressure; make_room on a refused plan evicts only unpinned reclaimable rows): accepted, as H3's.
  NIT F8: the streamed MOSS / Anima DiTs' few resident tensors stay per-tensor (small); (3), the test, still open.
  AUDIT 2 (0a7ee5a1, sonnet): no critical or high -- no path found releasing a recorded slot under a live module
  (the generation recorded is the one evict_tenant_exact compares; the rollback is destroyed after the module; no
  holder retains it; nested loads' marks nest). MEDIUM -- a rollback released the slot but did not reap it, so its
  bytes stayed charged with no row (the retire path reaps): FIXED, reap after a release. LOWs FIXED: the record's
  and the rollback's failures said at error (never silent); the load's stream synchronised before the release
  (copies in flight); the error's wording ("held until restart", not "until reaped"); Gemma's Ada weight made first
  under Weights and the dequant copied into it inside the scratch scope (the order and the scratch's lifetime; the
  peak is the same weight + dequant as before). LOW accepted: a
  fill outside any loader leaves its record entry (16 bytes; none found). NIT (the SDXL/H3 claim holds for loads
  inside ModelLoader::load: the recipe-driven ones; H3's VAE scope's callers there too, as read).
  AUDIT 3 (2cff7620, sonnet): no critical or high. MEDIUM -- the rollback's stream sync shared the releases' try,
  so a sync re-reporting a sticky stream error skipped every release (the orphan F1 closed): FIXED, the sync in its
  own try, said, the releases run regardless. LOW (a hung device blocks the unwinding thread at that sync, as the
  success path's sync would): accepted. LOW -- the doc claimed a smaller Gemma peak: CORRECTED. LOW -- the copy_ into
  a pre-sized weight would broadcast a wrong shape: FIXED, an explicit shape check. NIT -- the LTX DiT's Ada NVFP4
  branch had the same scratch-under-Weights pattern inside its fill slot: CONVERTED the same way (owner rule: every
  case). NIT (an error logged under the arena lock, as the file does elsewhere): accepted.
  AUDIT 4 (5e58432a, sonnet): no MEDIUM+. The ring order is RIGHT now where it was not: the streamed LTX block's
  declared ring layout holds the block's own tensors (configure_lookahead), and the old branch bumped u8 / scale /
  bf16 into the ring entry too -- past its declaration ("streamed block exceeds its declared ring storage"): the
  Ada (no fp4 tensor cores) streamed NVFP4 LTX DiT could not have run. LOW -- the rollback's inner sync catch took
  std::exception only: FIXED, any throw. NITs (the two branches' comments: the connector's load, and load_block's
  ring/slot context): FIXED.
  **E29 READING (2cff7620 on glucose, 16:02-16:27 local, 401 stage runs):** every former per-tensor load now
  reserves one contiguous slot: MOSS's text encoder (3,727 MiB -- E29's own load, on cuda:1 17 times, every one a
  slot), VAE (320 MiB), DiT (5,162 MiB per baked payload), gemma4 vision (1,086 MiB), H3's audio VAE (247 MiB);
  SDXL's UNets and H3's slots as before. Reloads reclaim or recarve their vacant slot with 0 driver calls (the
  moss_text cold load 358-454 ms). 0 errors, 0 non-finite, 0 edge-granule or execution-plan refusals (the one
  `REFUSED` line is a capacity claim: 4 SDXL in flight, cap 4), every op at 0 conflicts / 0 unplanned, 0 discards.
  (3) is the live load itself: E29's exact load, on its exact card, at its budget, now one span; E29 closes after a
  day of readings with no edge-granule refusal (its rate was two a day). 5e58432a / 23aba476 (the rollback's sync,
  the LTX Ada branches) go with the next build.
- [ ] **(c5i) The Ada streamed NVFP4 LTX DiT's per-linear dequant scratch is in no plan (found by E29's audit 4).**
  load_block_streamed_ dequantises each NVFP4 linear (u8 + scale + a [rows, in] bf16 result, ~100-250 MiB for a
  feed-forward linear) on the copy stream, every block, every step, now under Transient (5e58432a); the streamed
  plan declares the ring entries and the forward's scratch, no load-scratch term. Before 5e58432a this path
  overflowed its ring declaration, so it never ran (no reading exists). FIX: the streamed plan's load term -- the
  largest linear's dequant scratch -- declared beside the ring (sucrose / maltose are the Ada cards that would run it;
  read whether any LTX NVFP4 job is routed to an Ada card at all before sizing).
  READ (12-21 16:4x, prod queue's last 150,000 jobs by worker and type, read-only; GET /api/v1/status per burrow):
  VIDEO ran only on worker 43 (glucose: 5090 + 5080) and 45 (2,295 -- by elimination sucrose, three 5090s); maltose
  (41: 4070 / 4070 Ti / 4070 S, Ada) ran no VIDEO; carbohydrate's one 4070 and worker 42 run EMBED. So the Ada
  NVFP4 LTX branch has no route in the fleet today: (c5i) cannot be read, and a load term sized blind would be a
  guess (owner rule: no guessed sizes). Held OPEN with its trigger: the first VIDEO routed to an Ada card (a
  routing change, or an Ada card added to video) is planned with the term first -- the routing change carries
  (c5i)'s fix and its reading. Burrow id 45 resolved: sucrose.
  DESIGN DECIDED 12-24 17:5x (for its trigger): the term is MEASURED, never sized by hand -- the streamed plan runs
  one block's load_block on Meta under a load measure (MetaLoadMeasure, E42's mechanism: the Off phase's pool
  growth) for the largest NVFP4 block, so u8 + the blocked scale + dequant_nvfp4_to_bf16's own temporaries are
  counted as the card allocates them, and declares that beside the ring as the streamed plan's load term. Not
  written now: the branch runs only where has_nvfp4_tensorcores is false (pre-Blackwell), glucose's two cards are
  Blackwell and no Ada card is routed VIDEO, so neither the fix nor its reading can be exercised -- untested code
  is not production-ready. Held OPEN on the trigger above.

- [x] **E28** (CLOSED 12-24 16:3x: 0 template discards and no repeated not_prepared probe in every P3 reading of 12-23 20:00-12-24 15:13 (six builds)) (FOUND 12-20 05:13 on glucose, the P3 reading; FIX WRITTEN 12-20, built with E23's next build) **P3's
  measure mixed coverage probes' traces with jobs', so "traces settled" could not be read.** Evidence: the [plan]
  lines of one moss_dit_sample "992x800" job at 05:11:21-26 trace "symbol moss.latent_h outside its verified range"
  eight times in five seconds, and the `[plan-offsets]` regions beside them run 503 to 1,836 MiB: different sizes,
  the job's coverage probes (plan 2.4 C), which plan_stage runs as ordinary requests (PlanProbeScope) and which are
  SENT to sizes no template covers. GET /plan's per-op `full_traces` and `answered` counted them as traffic, and
  nothing on the [plan] line said which request was a probe. A second error in the same measure: `answered` counts
  every template evaluation that applied, the ones R3 then verified with a full trace included, so "answers over
  answers and traces" counted a verified answer twice. Corrected reading of the hour-by-hour shares (05:13 reading
  below): the share is flat hour on hour (moss_vae_decode 60% -> 60%, vae_decode 57% -> 56%, moss_dit_sample 92% ->
  93%) while the trace RATE fell with prod's night traffic, so neither number said whether jobs' coverage had
  filled. FIX (plan_cache.hpp/.cpp, http_server.cpp): count_trace files a probe's trace under `probe_traces`, so
  `full_traces` is jobs' alone; every request's outcome (its [plan] line's word: template, memo, template+verify,
  template+check, trace, trace-shared, exact-memo, book, ...) is counted per op by who asked (`outcomes.job`,
  `outcomes.probe`); a probe's [plan] line carries `probe=1`. The P3 measure from the next build: per op, jobs'
  full traces per hour by kind, and jobs' answer share = (template + memo + exact-memo + book) over jobs' outcomes.
  P3's closing test is unchanged: 0 discards, and jobs' full traces per hour settled to the periodic-check floor.
  AUDIT (12-20, no finding above LOW; all fixed): (1) a trace is counted once, by its single flight's leader, so a
  job that waited on a probe-led flight shows the trace under `probe_traces` and its own need as outcome
  "trace-shared": documented (plan_cache.hpp), the P3 measure reads jobs' needs from `outcomes.job`; (2) a request
  ending in an exception counted a trace but no outcome: now counted "threw" (a scope guard in plan_stage), so
  outcomes sum to the requests past a probe's checks (a probe refused before planning stays in `probes`); (3) the
  outcome count allocated a string per request under the cache's mutex: the maps look the word up by its view;
  (4) the outcome words are listed exactly (answered with no trace / answered and verified / traced, the exact
  tier's "exact", "exact-memo+check", "exact-memo+mismatch" among them; "exact-memo+check-failed" and
  "template+trace-failed" since 12-23, E39); a job's stage planned ahead of its inputs
  (PlanAheadScope) counts as a job's, by design; (5) lock order (entry, then the cache's mutex) unchanged.
  AUDIT 2 (of 19a4a812 at bea133ff; all fixed): the catch-all "threw" also counted (MEDIUM) a probe's `exact_tier`
  refusal, thrown after the guard, and (MEDIUM) every PlanNotBuilt, a normal miss under PlanNoTraceScope that
  its caller rebuilds. Now the throw site names the word: none for the refusal (`probes` counts it), "unbuilt"
  for PlanNotBuilt, "threw" for the rest; the answer share's denominator leaves "unbuilt" out (the miss is asked
  again once built). The count runs in a destructor that cannot throw (bea133ff).
  AUDIT 3 (of 4afedfe7; all fixed): "threw" still took (MEDIUM) PlannedBeforePreparation and
  AheadAllocationRefused, which a stage planned ahead of its weights or allocation throws and its caller plans
  again (scheduler_driver's ahead builds and probes), and (LOW) a PlanProbeRefused thrown by a builder inside the
  request. Naming words at throw sites kept missing cases, so the count moved to one place: plan_stage is now a
  wrapper that catches, names the exception by its type (end_word: none for PlanProbeRefused, "unbuilt",
  "unprepared" (narrowed by audits 4 and 5 below), else "threw"), counts it when the request was past the probe's checks and had not logged, and
  rethrows; plan_stage_counted is the old body. The count cannot replace the request's own exception (a failed
  count is dropped). The answer share's denominator leaves "unbuilt" and "unprepared" out.
  AUDIT 4 (of 9646f801; all fixed): (MEDIUM) "unprepared" is a miss only under PlanAheadScope; an ordinary build
  meeting unprepared weights is a defect (scheduler_driver classes and says it), so it is "threw" now; (LOW) the
  log lambda set `logged` before its count, so a throw between them lost the outcome: `logged` is set right after
  the count.
  AUDIT 5 (of e598554e; all fixed): (MEDIUM) a coverage probe of an input-less stage runs without PlanAheadScope
  and may meet a preparation released after the stage ran (moss_pipeline's note; scheduler_driver counts it
  `not_prepared` and asks again): "unprepared" now covers PlanAheadScope OR a probe; an ordinary job's build that
  meets unprepared weights stays "threw". (LOW) end_word's comment updated; (NIT) the AUDIT 3 line points here.
  AUDIT 6 (of 00583fc7; no defect): (NIT, fixed) the verification-trace handler rethrew PlannedBeforePreparation
  quietly only under PlanAheadScope, so a probe's verification that met a released preparation logged a `[plan]`
  warning (which the P3 reading counts as a defect): it now rethrows for a probe too, as end_word names it; (LOW,
  fixed) the wording: "unprepared" means its caller asks again, and a stage never prepared would show as repeated
  `not_prepared` in GET /plan's `probes` and `ahead` per op.

- [x] **E27** (CLOSED 12-20 00:3x: both parts fixed and verified on glucose, 6cf3587f + 5497497b) (FOUND 12-19 23:32 on glucose, the LTX ancestral targeted set, a tripwire): an LTX text encode's
  45 MiB streaming ring was REFUSED on a card packed to its budget ("funding the span and its edge granules
  passes the budget", held 32,270,974,976 > budget 32,266,780,672: 4 MiB = two 2 MiB granules), then the ring's
  designed recovery evicted 5,217 MiB (a 320 MiB MOSS VAE and a 4,897 MiB SDXL UNet) and was served; the job
  passed. Two defects:
  1. OVER-EVICTION (CAUSE FOUND 12-20 00:0x, FIX in the next build). My first reading (44bf29d9: the reclaim's target on the ledger's
     free bytes, the stop on the arena's) had the direction backwards, the audit showed: available_bytes() is the
     arena's admissible bytes LESS the fenced idle backing, so the old target was the lower one; 44bf29d9 made the
     reclaim evict more and is reverted. The cause: `evict_unpinned_for` counted only the arena's
     admissible_after_fences(), which an evicted tenant's backing reaches only once its harvest and stream fences
     complete, so the 320 MiB VAE's release counted for nothing and the loop went on to the 4,897 MiB UNet. A
     credit of the released rows' bytes (3360d034) was audited unsound and reverted: a row's bytes are credited
     when its slot release is skipped or vetoed, the start snapshot goes stale under other lanes, and the hook's
     callers do not wait (a credit-only stop becomes a fence_blocked re-queue). A vacated slot span is already
     counted as fenced idle, so which release the cover did not show (a band tenant's blocks behind stream events,
     a vetoed slot release) is not known from the log: each eviction now logs its cover against the need, so the
     next occurrence says where the bytes were. Part 2 removes the trigger for planned rings.
     **EVIDENCE 12-19 23:49 (glucose on 14cc8f58, the LTX set: 2/2, 0 tripwires, no ring refusal: part 2 holds):**
     the new log line shows the over-eviction is general and LTX-specific: on cuda:1 evicting LTX-Gemma3
     (10,315 MiB), the audio connector (769) and the connector (3,075) left `covered` at 214 MiB (need 11,152);
     on cuda:0 Gemma3, both connectors and LTX-DiT (10,826 MiB) left it at 1,770 (need 6,006), and it rose only
     when SDXL's clip_l (+220) and clip_g (+1,326) were dropped. So an evicted LTX component's backing is not
     counted by `admissible_after_fences()` when the eviction loop reads it, while an SDXL component's is: every
     eviction on a card holding LTX components retires every warm LTX component before it reaches one that
     counts. Not the pipeline's handles (LtxPipeline releases text, connectors and DiT at each stage's end:
     ltx_pipeline.cpp 711, 730, 1201). NEXT: where an LTX component's device copy lives (slot vs band) and what
     its unload leaves (harvest in flight, pending blocks behind stream events, a reference the unload hook does
     not drop), by reading component_on's placement and the unload hook for LTX subkinds.
     **CAUSE (glucose 12-20 00:0x, ab907418's log of the space after each eviction):** every evicted LTX
     component's bytes went to the arena's PENDING frees (cuda:0: pending 11,050 -> 25,755 MiB across Gemma3, both
     connectors and the DiT, committed and idle unchanged, covered 1,736 of 6,112 needed); SDXL's slot-backed CLIPs
     raised idle and covered at once. LTX components load through the band path (per-tensor allocations); their
     blocks are freed behind the stream events of their last use and count as idle only once drained, and nothing
     drained them between evictions (the components were idle, heat 0.08-0.09: their events had long fired).
     settle_pending's note (51 reclaims, 0 MiB recovered) came from evictions that were not band-backed.
     **FIX:** after each eviction, the arena's pending frees are settled NON-BLOCKING (a fired event is a query,
     none is waited on), so the cover shows what the eviction released and the loop stops there; nothing is
     credited that was not released and passed its fences. Its limit, by the no-wait rule (settle_pending's
     note): a block whose event has not fired yet (a component still in use on its stream) is not counted, so an
     eviction during such use can still take one tenant more than it needs; mitigated, not closed for that case.
     AUDIT of 6cf3587f: never blocks, only fired events release, settled blocks are admissible at once, lock
     order unchanged. VERIFIED 12-20 00:3x (glucose on 6cf3587f; LTX set 2/2, upscale 8/8, 0 tripwires, 0
     `[error]` lines): every eviction now takes one component and stops (cuda:1 Gemma3 alone: covered 11,264 of
     11,152 MiB needed; cuda:0 Gemma3: 12,816 of 6,110), pending 0 after each, where one ask took ~25 GB before.
     Part 2 verified by the same runs: no ring refusal.
  2. THE GRANULE SHORTFALL (FIXED in the next build): the plan's ring bytes (streaming_ring_bytes:
     tensor-aligned entries) were admitted as bytes, but the card funds whole granules: a ring span of S bytes
     covers up to ceil(S / g) + 1 granules. The ring's own comment records the same on maltose (12-08, 4 MiB
     short, five jobs failed before the recovery existed). Now streaming_ring_bytes(layouts, depth, granule)
     charges each layout's ring as one span, rounded to whole granules plus one: the card's granule
     (card_ring_granule: its arena's) travels in StreamingDepths from card_streaming_depths, which every
     streamed plan already asks; the LTX text encoder asks card_ring_granule directly. Every ring site goes
     through it (stream_blocks' four callers: MOSS, Flux2, Anima, Z-Image; the Anima and Z-Image calls missed in
     5497497b, caught by its audit before the build), the two SDXL text and UNet sites that had their own formula
     included (duplication removed; their entries were already aligned, so only the granule term changes). Admission now commits a ring at what the card funds, so the recovery does not run on a planned
     ring; one granule more per ring is the cost.
- [x] **E26** (CLOSED 12-20: on every glucose build since 6ff6fe7d the LTX ancestral set passes with 0 `[plan]` errors and 0 discards) (FOUND 12-19 23:12 on glucose, the P3 reading of 23:3x; FIX in the next build): ltx_dit_sample's
  template discarded twice ("operator aten::randn_like has no shape rule"): the LTX sampler's stochastic steps
  (ltx_pipeline.cpp:1133, 1185) call torch::randn_like, which plan_rules.cpp did not list. A fresh tensor of its
  input's sizes, as empty_like: added to like_factory's list. (The other samplers draw through sampler.cpp's
  randn_like_gen, which calls randn with the sizes.) Closes on 0 such discards on the fixed build.
  AUDIT of 6ff6fe7d: both overloads (with and without a generator) reach the rule as aten::randn_like, which
  reads input 0 only; to confirm on glucose: the generator overload on a meta tensor traces (no rule failure, no
  R1 mismatch). Its sweep for other unruled random operators found only at::randint in train_autograd.cpp's
  kernel self-test and uniform_ in train_state.cpp's adapter initialisation: neither runs under a plan trace
  (real tensors), so neither needs a rule.
- [x] **E25** (CLOSED 12-20: 0 `round_` discards on every glucose build since 078e1231) (FOUND 12-19 22:39 on glucose, build d08fc15b; FIX 078e1231, built with step 8): every SDXL
  vae_decode template was discarded ("operator aten::round_ has no shape rule", 116 lines in the first minutes),
  so the keys fell back to exact traces. `unit_to_bytes` (E23 7a) rounds in place, and plan_rules.cpp listed
  `aten::round` but not `aten::round_`. Fixed by adding it to the elementwise rules (every other in-place op
  7a uses, clamp_/add_/mul_/sub_, was already there). It closes when glucose shows 0 such discards on the
  fixed build.
- [x] ~~**E24** (12-19 19:15 local)~~ **WITHDRAWN 12-19 19:40: not a defect; my reading was wrong.** I read the
  template store's fixed 2,048-entry bound (`plan_cache.cpp:843`, at its bound all day) as evicting keys that then
  traced again, from `h3_vae_decode`'s answered count falling. Both parts were wrong. (1) My script summed every
  field of `answered` (count, p50, p99 and max in ms) instead of `count`; read by count, no op's counters fall. (2)
  An evicted key is read back from the disk store (`[caches] plan_disk_cache_gib`, on at 4 GiB on glucose) with its
  variants and verification state (`Cache::entry`, `store::load`), so eviction costs a disk read, not a trace; and
  the per-op counters (`op_records_`) are kept apart from the entries, so eviction never lowers them. The 2,048
  bound is a memory cache over the disk store.
**P3 READING 12-19 19:10 local, CORRECTED 19:40 (glucose daemon of 13:15 local, a build carrying E21's 4x
reuse bound (e7c66a3c); rates over the last 2.8 h, 16:30-19:20 local, serving traffic; answers by `answered.count`).**
GET /plan at 01:19:53Z: settle_checks 70,134, differences 0, refusals 0, errors 0; failures 0; forecasts 0 misses;
traces 34,855, evaluations 127,841, keys 2,048 (a memory cache over the disk store: E24, withdrawn), variants
3,003. 0 discards on every op (the daemon's whole window, and the log's `[plan]` lines). **Overdrafts: 0 in 13,177
stage runs** since the 13:15 boot (`[execution-fit]` planned >= peak on every line), 48 of them H3 text encodes:
E21 and E22 close on this. Probe outcome `failed`: moss_ref_encode0 14, the probe that met its stage's released
picture (fixed in 9700a2f3, not yet built: counted `not_prepared` now). Full traces per hour, template answer share
(answers over answers and traces), and the largest trace kinds:
- MOSS: dit_sample 307/h, 89% (R3 range 501, division 248, no variant applies 58); init_latent 133/h, 94%;
  text_encode 164/h, 86%; hires_encode 143/h, 87%; vae_decode 643/h, 74% (R3 range 980, no variant yet 346,
  division 171); dit_sample_hires 11/h, 83%; ref_encode0 29/h, 52%; enhance_source 6/h, 31%.
- SDXL: vae_decode 1,463/h, 70% (3,144 of its 4,096 traces are periodic checks); vae_encode 463/h, 66% (1,060
  periodic); denoise_base 121/h, 45% (no variant yet 145, division 70, no variant applies 50); denoise_hires 28/h,
  44% (no variant yet 63); text_encode 47/h, 50% (no variant yet 88, periodic 45); cohort_hires 6/h, cohort_base 2/h.
- upscale/rrdb 225/h, 66% (520 periodic). Anima: vae_decode 41/h, 77%; dit_sample 4/h, 78%; init_latent and
  text_encode under 5/h, first traces. LTX and H3 under 5/h each, except ltx_vae_decode 20/h (55%); embed 3/h
  (periodic only); bgremove all answered.
No work item closed: 0 discards and 0 overdrafts hold, but the R3 and first-trace rates have not fallen to a settled
level (MOSS vae_decode and SDXL denoise_base still add new variants every hour). E21 and E22 are CLOSED by this
reading. The day's engine fixes (9700a2f3, b6c3c864 and the E-series) are not yet on glucose.

**P3 READING 12-19 21:3x local (glucose restarted 21:20 on 46d98f13; the day's E23 diagnostics and the model-file
typing restarted it six times since 19:38, each with a fresh plan store, so this window is minutes long).** GET /plan:
settle_checks 41, differences 0, refusals 0, errors 0; failures 0; forecasts 0 misses; 0 discards on every op; 0
`[plan]` warning or error lines; probe outcome `failed` none (moss_ref_encode0's 14 of the earlier windows are gone
with 9700a2f3, confirmed). keys 117, variants 117, traces 64 (vae_decode 62 first traces, no template answers yet:
the store is new with the build). No rate is judgeable in this window; no item closed. Items 3, 4, 5, 8, 9, 11, 12
stay open; the next window is read once glucose has run hours without a restart.

**P3 READING 12-19 23:3x local (glucose restarted 23:03 on e6b32079: E23 step 8's measurement and E25's fix; the
window is half an hour, prod traffic plus the targeted upscale set).** GET /plan: settle_checks 351, differences 0,
refusals 0, errors 0; offset_checks 376, offset_errors 0; failures 2 = the two discards of E26 (ltx_dit_sample,
`aten::randn_like` without a shape rule: fixed, next build). E25 holds: 0 `round_` discards. No probe failures, no
forecast misses. keys 645, variants 724, traces 1,208. Template answer shares (answers over answers and traces) in
this first half hour, the store new with the build: moss_init_latent 83%, moss_text_encode 78%, moss_dit_sample 76%,
sdxl vae_encode 47%, sdxl vae_decode 43%, anima_vae_decode 42%, moss_vae_decode 34%, sdxl denoise_base 17%, upscale
rrdb 6% (172 of its 183 traces "no variant yet": the upscale keys are new with E23 7a's encodings and target). No
rate is judgeable in half an hour; no item closed. Items 3, 4, 5, 8, 9, 11, 12 stay open.

**P3 READING 12-20 01:13 local (glucose restarted 00:26 on 6cf3587f, the E27 build: a 47-minute window of prod
traffic and the targeted sets).** GET /plan: settle_checks 5,006, differences 0, refusals 0, errors 0; offset_checks
5,044, offset_errors 0; failures 0; 0 discards on every op; 0 `[plan]` warning or error lines; no probe failures, no
forecast misses. keys 1,208, variants 1,405, traces 3,546. Template answer shares (answers over answers and traces),
the store new with the build: tagger 100%, moss_dit_sample 90% (580 traces), moss_text_encode 77%, moss_dit_sample_hires
73%, ltx_text_encode 64%, moss_vae_decode 48% (954 traces), moss_init_latent 44%, anima_vae_decode 42%, ltx_connect
42%, sdxl vae_decode 40% (701), sdxl vae_encode 40%, upscale rrdb 26%, moss_hires_encode 23%, sdxl denoise_base 23%,
denoise_hires 14%, ltx_vae_decode 12%, ltx_dit_sample 8%. No rate is judgeable in 47 minutes; no item closed. Items 3,
4, 5, 8, 9, 11, 12 stay open; the next window is read after glucose runs hours unrestarted (no glucose restart is
planned until E23's next build).

**P3 READING 12-20 03:13 local (same daemon as 01:13, unrestarted since 00:26 on 6cf3587f: a 2 h 47 min window of
prod traffic; trace rates from the snapshot record, all-window mean against the last hour, 08:09-09:13Z).** GET
/api/v1/plan: settle_checks 16,611, differences 0, refusals 0, errors 0; offset_checks 16,733, offset_errors 0;
failures 0; 0 discards on all 32 ops; 0 `[plan]` warning, error or critical lines in the run's log; forecasts 0
misses. keys 1,931, variants 2,471, traces 9,792. Per op (answer share = answers over answers and traces; full traces
per hour, window mean -> last hour; last hour's traces by kind):
- moss_dit_sample 91% (15,436 answers); 577 -> 486/h; R3 division entry 228, symbol range 240, no variant yet 21,
  no variant applies 21, periodic 5.
- moss_vae_decode 56%; 986 -> 924/h; symbol range 605, no variant yet 92, periodic 76, loop count class 71,
  division entry 69, no variant applies 66.
- sdxl vae_decode 52%; 762 -> 746/h; periodic 194, symbol range 196, division entry 187, no variant yet 120,
  no variant applies 69, loop count class 25.
- moss_text_encode 83%; 264 -> 234/h. moss_init_latent 66%; 110 -> 97/h (symbol range 85).
- sdxl vae_encode 52%; 206 -> 148/h (periodic 97 of them). upscale rrdb 48%; 129 -> 74/h (periodic 26).
- sdxl denoise_base 21%; 51 -> 73/h (no variant yet 50). denoise_hires 15%; 18 -> 16/h. text_encode 14%; 24 -> 33/h.
- ltx_vae_decode 29%; 22 -> 11/h. ltx_dit_sample 19%, ltx_image_encode 42%, ltx_text_encode 71%, ltx_connect 55%:
  each under 6/h. H3 ops 12-45%, each under 5/h. tagger 100%; anima ops no traces in the window.
Reading: correctness holds on every op (0 discards, 0 settle differences, 0 offset errors over 16.6k checks). Coverage
is NOT settled: the high-traffic ops' rates fall only 5-15% hour on hour (moss_dit_sample 577 -> 486, moss_vae_decode
986 -> 924, vae_decode 762 -> 746), and R3 range and division entries plus "no variant yet" still dominate, so new
sizes are still arriving faster than R3 covers them. No item closed; items 3, 4, 5, 8, 9, 11, 12 stay open. The next
reading continues on this daemon; the closing test is the per-op rate falling to its periodic-check floor.

**P3 READING 12-20 05:13 local (same daemon, 4 h 47 min since 00:26).** GET /api/v1/plan: settle_checks 24,212,
differences 0, refusals 0, errors 0; offset_checks 24,374, offset_errors 0; failures 0; 0 discards on all 33 ops;
0 `[plan]` warning, error or critical lines; forecast misses 0. keys 2,048, variants 2,749, traces 12,464. Last
hour's full traces (10:09-11:13Z) against the window mean: moss_dit_sample 280/h (437), moss_vae_decode 458/h (798),
vae_decode 77/h (474), moss_text_encode 144/h (215), moss_init_latent 68/h (95), rrdb 21/h (85). The fall is prod's
night traffic, not coverage: the per-hour share (answers over answers and traces, 08-09Z against 10-11Z) is flat,
moss_dit_sample 92% -> 93%, moss_vae_decode 60% -> 60%, vae_decode 57% -> 56%, moss_text_encode 87% -> 87%. Reading
the [plan] lines behind it found **E28**: the measure counts coverage probes' traces (sent to uncovered sizes by
design) as jobs', and counts a verified answer twice. No item closed; items 3, 4, 5, 8, 9, 11, 12 stay open. The
closing readings are taken on the next build, with jobs' traces apart (E28).

**P3 READING 12-20 07:13 local (same daemon, 6 h 47 min since 00:26).** GET /api/v1/plan: settle_checks 28,797,
differences 0, refusals 0, errors 0; offset checks 28,996, offset errors 0; 0 discards on all 33 ops; 0 `[plan]`
warning, error or critical lines. Last hour's full traces (12:10-13:13Z) against the window mean, as morning traffic
rises: vae_decode 848/h (542; 678 of them periodic checks), vae_encode 248/h (136; 219 periodic), rrdb 162/h (90;
116 periodic), moss_vae_decode 97/h (617), moss_dit_sample 101/h (344), denoise_base 66/h (41), ltx_vae_decode 65/h
(46; 60 periodic). Coverage kinds (R3, "no variant yet") are a small minority of the last hour's traces on every
large op; the periodic check dominates SDXL and RRDB, which this measure counts as traces (E28 separates it as
"template+check"). Shares unchanged within a point of 05:13. No item closed: the measure is still E28's, so items 3,
4, 5, 8, 9, 11, 12 wait for the build carrying E28.

**P3 READING 12-20 09:13 local (same daemon, 8 h 47 min).** settle_checks 37,959, differences 0, refusals 0, errors
0; offset checks 38,248, errors 0; 0 discards on every op; 0 `[plan]` warning, error or critical lines in the log.
Last hour (14:10-15:13Z), daytime traffic: vae_decode 996/h (766 periodic checks), vae_encode 246/h (212 periodic),
rrdb 125/h (105 periodic), moss_vae_decode 393/h (215 R3 symbol range, 51 no variant applies, 40 no variant yet),
moss_dit_sample 180/h (99 R3 symbol range, 62 division entry), denoise_base 121/h (50 no variant yet, 26 no variant
applies). Shares: moss_dit_sample 91%, moss_text_encode 85%, moss_vae_decode 62%, vae_decode 58%, vae_encode 57%,
rrdb 52%, denoise_base 31%. MOSS's R3 symbol-range traces keep arriving as daytime sizes widen the seen range; they
are coverage, settled by E28's split measure, not judgeable on this one. No item closed; same reason as 07:13.

**P3 READING 12-20 11:13 local (same daemon, 10 h 47 min).** settle_checks 53,801, differences 0, refusals 0, errors
0; offset checks 54,225, errors 0; 0 discards on every op; 0 `[plan]` warning, error or critical lines. Last hour
(16:10-17:13Z): moss_vae_decode 654/h (440 "R3: a symbol's range", 110 periodic, 68 no variant yet), moss_dit_sample
285/h (164 symbol range, 100 division entry), moss_text_encode 169/h (128 symbol range), vae_decode 765/h (541
periodic, 141 division entry, 109 symbol range), rrdb 128/h (81 periodic), vae_encode 160/h (126 periodic),
denoise_base 91/h. Shares: moss_dit_sample 91%, moss_text_encode 85%, moss_vae_decode 66% (62% at 09:13),
vae_decode 63% (58%), vae_encode 60%, rrdb 56%, denoise_base 35%. The shares rise; the "symbol's range" traces do
not fall on MOSS after 10 h. Whether those are jobs' or coverage probes' (which aim at uncovered sizes, so they are
symbol-range traces by design) is what E28 separates; this measure cannot tell. **To check on E28's build: if jobs'
own symbol-range traces on moss_vae_decode do not fall, the range rule is too narrow for MOSS's size spread and is a
defect to open.** No item closed.

**P3 READING 12-20 13:13 local (same daemon, 12 h 47 min).** settle_checks 59,472, differences 0, refusals 0, errors
0; offset checks 59,952, errors 0. **DISCARDS: 2**, ltx_dit_sample at 720x1080x73 on both cards at 13:08:15, the
variant limit: **E30**, fixed in 06374347 (zero-byte operator workspaces), audit running. One execution-plan refusal
in the log, E29's (11:00:51). Last hour (18:10-19:13Z): MOSS traffic fell (moss_text_encode 4.8 traces/h,
moss_dit_sample 39/h, moss_vae_decode 88/h), so the MOSS symbol-range question of 11:13 is not readable here;
vae_decode 1448/h (1259 periodic), vae_encode 351/h (273 periodic), rrdb 146/h (102 periodic), denoise_base 121/h.
Shares: moss_dit_sample 91%, moss_text_encode 85%, moss_vae_decode 66%, vae_decode 64%, vae_encode 61%, rrdb 57%,
denoise_base 37%. No item closed; item 8's LTX ops reopen against E30 until the build proves it.

**P3 READING 12-20 14:10 local (same daemon, 13 h 44 min).** settle_checks 66,254, differences 0, refusals 0, errors
0; offset checks 66,790, errors 0. Discards: none new (the two at 13:08:15 are E30's, fixed in code, awaiting the
build). One more execution-plan refusal in the log (13:52:13, LTX text encoder), recorded under E29. Last hour
(19:10-20:10Z): vae_decode 1375 traces/h (1017 periodic), vae_encode 321/h (268 periodic), moss_vae_decode 212/h
(131 symbol-range, 70 periodic), rrdb 113/h (91 periodic), denoise_base 111/h (55 no variant yet), text_encode
69/h (56 no variant yet), moss_init_latent 68/h, moss_dit_sample 53/h, moss_text_encode 42/h (29 symbol-range).
Jobs' own MOSS symbol-range traces still appear; whether they are probes or jobs waits for E28's split. Shares:
moss_dit_sample 91%, moss_text_encode 85%, moss_init_latent 77%, moss_vae_decode 67%, vae_decode 66%, vae_encode
63%, rrdb 58%, ltx_vae_decode 42%, denoise_base 39%, text_encode 31%. No item closed (E28's probe/job split and
E30's proof are both in the next build).

**P3 READING 12-20 16:2x local (glucose restarted 15:31 on 70a2c86c and 15:49 on 6f743d24: E23 10c/10d, E28, E29 (1),
E30; the plan store starts again with each new build id).** settle_checks 8,225, differences 0, refusals 0, errors 0;
offset checks 8,301, errors 0. **Discards: 0** on every op, and 0 `[plan]` warning or error lines since 15:31; E30's
LTX set passed 9/9 with ltx_dit_sample at 0 discards. E28's split is live (GET /plan per op `outcomes` {job, probe}):
JOBS' own outcomes in the 35 minutes, as traces of all answers: vae_decode 691 of 48,586 (memo 45,473), vae_encode 134
of 18,403, moss_vae_decode 250 of 8,085, rrdb 130 of 5,513, text_encode 104 of 1,420, denoise_base 128 of 1,139,
ltx_vae_decode 162 of 1,356, moss_dit_sample 36 of 1,142, moss_text_encode 30 of 1,655; probes carry the rest
(moss_dit_sample's 6,364 probe answers, 28 traces). The trace rates of this window are the store refilling after a
new build id (most kinds "no variant yet" and "R3"), not a settled rate. No item closed; the next readings on this
daemon decide them, read on JOB outcomes now that probes are apart.

**P3 READING 12-20 19:xx local (glucose restarted 17:34 and 18:27 on the E23 measurement and pack builds; the plan
store refills with each build id).** settle_checks 5,687, differences 0, refusals 0, errors 0; offset checks 5,722,
errors 0. **Discards: 0** on every op; 0 `[plan]` warning or error lines since 18:27. Jobs' traces against their
answers in this window: vae_decode 481 of 4,421, moss_vae_decode 191 of 3,825, vae_encode 116 of 1,664, rrdb 86 of
850, moss_hires_encode 62 of 402, ltx_vae_decode 64 of 404, denoise_base 40 of 131, moss_dit_sample 27 of 315: the
store refilling after the restart. No item closed: the restarts of this round of E23 work keep each window short;
the readings after step 9's build, on one daemon for hours, decide items 3-12.

**P3 READING 12-20 21:1x local (glucose on f58354d6 since 18:27, 2 h 50 min unbroken).** settle_checks 17,579,
differences 0, refusals 0, errors 0; offset checks 17,723, errors 0; evaluations 32,802, memo hits 82,403, traces
9,928. **Discards: 0** on every op; 0 `[plan]` warning or error lines. Template answer share since the 20th:
tagger 100%, moss_dit_sample 98%, moss_dit_sample_hires 94%, moss_text_encode 93%, moss_hires_encode 84%,
moss_vae_decode 82%, ltx_text_encode 80%, ltx_connect 79%, moss_init_latent 79%, vae_encode 60%, vae_decode 54%,
rrdb 49%, denoise_base 44%, h3 ops 25-46%, text_encode 14%, cohort ops 0% (no variant yet). Traces are still
R3 coverage ("a symbol's range", "a division entry") and "no variant yet" on the sizes this window met first, plus
the periodic checks (vae_decode 303, vae_encode 145, rrdb 77): coverage still filling, not settled. No item closed;
the next reading follows step 9's build (9.6), on one daemon for hours.

**P3 READING 12-20 23:1x local (glucose restarted 11 times since 21:39 for E23 step 9.6: 10c4d875 through
fb1b8492, the last at 23:05).** Since 23:05: settle_checks 169, differences 0, refusals 0, errors 0; offset checks
176, errors 0; evaluations 5,475, memo hits 552, traces 146 (the store refilling on each build id). **Discards: 0**
on every op; 0 `[plan]` warning or error lines in any of the twelve logs of tonight's restarts. No item closed: 9.6's
rounds keep each window minutes long; items 3-12 are read once 9.6's shadow measurement runs on one daemon for hours.

**P3 READING 12-21 01:1x local (glucose on 4feb545b since 12-20 23:35, 1 h 38 min).** settle_checks 21,228,
differences 0, refusals 0, errors 0; offset checks 21,266, errors 0; evaluations 33,461, memo hits 43,689, traces
8,123. **Discards: 0** on every op; 0 `[plan]` warning or error lines. Traces still filling: moss_vae_decode 1,399,
moss_hires_encode 722, vae_decode 713, rrdb 249, moss_init_latent 237 since the build (store refill after tonight's
restarts, R3 coverage). Template share: tagger 100%, moss_dit_sample 98%, moss_dit_sample_hires 97%, moss_text_encode
92%, moss_vae_decode 90%, moss_hires_encode 88%, ltx 42-70%, h3 12-49%, SDXL 26-45%. No item closed: traces are not
settled within this window; the next readings on this build decide.

**P3 READING 12-21 02:1x local (glucose still on 4feb545b since 12-20 23:35, 2 h 40 min).** settle_checks 32,827,
differences 0, refusals 0, errors 0. **Discards: 0** on every op; 0 `[plan]` warning or error lines. Traces have not
settled: the last hour's full traces per hour are vae_decode 445, moss_vae_decode 285, vae_encode 120, rrdb 72,
moss_dit_sample 55, moss_init_latent 53, moss_text_encode 51, ltx_vae_decode 42 (kinds mostly "R3: a symbol's
range" and "R3: a division entry", plus "no variant yet" from the store refilling). Template share: tagger 100%,
moss_dit_sample 98%, moss_dit_sample_hires 96%, moss_text_encode 91%, moss_vae_decode 87%, moss_hires_encode 86%,
ltx 43-79%, h3 25-50%, SDXL 5-52%. No item closed; the next readings on this build decide.

**P3 READING 12-21 05:3x local (glucose on 44fb45d1 since 04:35, after nine builds tonight for 9.6 (c5)).**
settle_checks 7,267, differences 0, refusals 0, errors 0. **Discards: 0** on every op; 0 `[plan]` warning or error
lines. Traces refilling on the new build id (moss_vae_decode 686, vae_decode 274, moss_dit_sample 120 since the
store's reset; negative per-hour figures are the counters' reset at restart). No item closed: (c5b)'s fix is the
next build, so the settling window starts after it.
**P3 READING 12-21 07:2x local (glucose restarted seven times since 05:3x for (c5b)/(c5b'): f9d44b90 .. 771e4e5a,
two of them one-boot plan_trace_dir captures; the current boot minutes old).** settle_checks 0 (counters reset with
the boot), differences 0, refusals 0, errors 0. **Discards: 0**: no `template discarded` and no `[plan]` error line in
any of today's 25 boot logs (the last discards on record are 12-20 13:08, ltx_dit_sample 720x1080x73 "variant limit",
already read). Per-op trace rates cannot be read across seven restarts in one hour (each new build id empties the
store and the counters); the snapshot holds only h3_image_encode (1 trace) and the tagger (5,040 answers, 100%
template). No item closed: the settling window is a stretch of hours on one build, which starts once (c5b') is
fixed and glucose stays on one binary.
**9.6 SHADOW READING (same window, GET /plan offsets.run per op):** FOLLOWING THEIR PLANS (0 conflicts, 0 lost):
h3_vae_decode (18 stages, 11,829,924 matched, 72 run-only), h3_dit_sample (1,743,467 / 193), ltx_dit_sample
(4,446,184 / 141), denoise_base (703,337 / 941), denoise_hires, text_encode, vae_decode, vae_encode, rrdb (64,643 /
230), ltx_connect, gemma4_vision, h3_image_encode, anima dit/init/vae, moss_text_encode (390,848 / 1,210).
CONFLICTS (served from the pool in shadow): moss_dit_sample 1,007,484 of 5,314,938 (19%), moss_dit_sample_hires 27%,
moss_vae_decode 4.6%, moss_init_latent 3.9%, moss_hires_encode 1.6%, ltx_image_encode, ltx_vae_decode, h3_text_encode
(8). HELD: ltx_text_encode 10 of 23 stages, h3_text_encode 1, anima_text_encode 1 (text encoders keep a tensor past
the stage: read which, (c6)). NO MATCH: h3_audio_decode (39,960 run-only, 0 matched: its run makes no plan_repeat
the program has, as MOSS dit_sample's short path). Every lost count 0: the cursor walks all of them.

**(c5) FIRST READING (12-21 01:2x, plan_eval_bench --sites on three stored moss_vae_decode keys):** sites 364 and
365 sit in one step body (66/67, 18 ops) beside library use 55: `alloc 364; free 364 (ordinal 8, the next op);
alloc 365; free 365`. The program frees 364 before 365 is made, so their one offset is the plan's right answer to
its program; the run keeps 364 alive past 365's making. Not a cursor mismatch (the order is within one body, both
512-byte instances matched in sequence): a free order the Meta trace records differently from the CUDA run. Lead:
512 bytes fits a GroupNorm's per-group statistics (mean, rstd of N x 32 fp32), made beside an operator use: the
Meta path and the run's kernel (group_norm_nhwc at run?) release them in another order. Next: name the op that makes
364 (a fresh trace keeps makers), then compare its Meta and CUDA implementations' tensor lifetimes; a fix there is
a fix of the trace (the program must be the run's order), never of the offsets.
**(c5) SECOND READING (12-21 01:3x, code read):** the 512 bytes are row_streaming.hpp's group_stats (MOSS's row-
streamed VAE decode): per strip `sum.add_(deviation.sum(..., kDouble))` then `squares.add_(deviation.square_()
.sum(..., kDouble))` -- two [B, G] fp64 temporaries, B 2 x G 32 x 8 = 512 bytes, each freed at its statement's end:
the program's `alloc 364; free 364; alloc 365; free 365` exactly. The first strip also makes `sum` and `squares`
(fb::zeros, [B, G] fp64: 512 bytes too), alive across every strip. Several same-size allocations of very different
lifetimes in one body: the window match takes the FIRST planned op of the asked size, so a run whose same-size
allocations come in another order than its trace's (or whose strip count makes a strip another body) pairs a
long-lived accumulator with a temporary's site, and the range it keeps is the one the plan reuses -- the measured
conflict. So (c5)'s leading cause is the match among equal sizes, not a lifetime the run keeps longer. NEXT
(design): the cursor's match among same-size candidates -- the order in which the run makes them is the trace's
when the run follows its program, so a mismatch is the program's order not being the run's (a body chosen wrongly,
a fold); first check, with the run trace on a quiet card, that the strip loop's passes map to the planned bodies
(head pass 0 makes the accumulators, middle passes do not).
**(c5) THIRD READING (12-21 03:3x, LibTorch 2.13 source) -- CAUSE FOUND:** the conflicting runs show folded=0
(every loop's run count is its plan's), so the pass-to-body mapping is exact and not the cause. The cause is in
ATen/native/cuda/Reduce.cuh (gpu_reduce_kernel, lines 1258-1267 and 1368-1377 of the installed header): a CUDA
reduction whose config.should_global_reduce() (few outputs over many inputs: group_stats' [B, G] = 64 sums over a
whole strip, exactly that) allocates `buffer` (global_memory_size()) and `semaphores` (sizeof(int) * grid.x, a few
bytes: 512 once aligned) from the caching allocator directly, AFTER the op's output exists and while it lives;
AccumulationBuffer (line 991) does the same when the accumulator type is wider than the output. The Meta trace runs
no kernel, so the program has none of these: the run's semaphores (512) took the plan's next 512-byte site (365),
whose planned range is the output's (364, freed in the program before 365 is made) -- live in the run: the measured
conflict, and every later 512-byte match of the body one site late (834 per run). Size-only matching can never tell
a kernel's workspace from a planned instance of its size; the run's own state can: a planned range is free at its
planned instance's making whenever the run follows its program, so a match whose range is live is NOT the planned
instance. DECISION 9h' (supersedes 9h's "a conflict goes to the pool" for live ranges): such a match is undone
(StageCursor::unmatch(): the cursor stands where it stood, its skipped and matched counts restored) and the
allocation is the pool's, counted `unplanned` (GET /plan offsets.run, the run report line, first_unplanned=[...]);
the planned instance, still to come, takes its site. `conflicts` now means only a range past the region's end (the
plan's defect). A run that keeps a planned instance longer than its program (the other way a range can be live) is
handled alike: its next same-size instance waits for that site or a later op of another size moves the cursor past
it -- 9h's check keeps every placement safe either way. Alternatives rejected: modelling Reduce.cuh's workspaces in
the Meta trace (their sizes depend on the device's launch config: SM count, block shape -- a CUDA-only fact, and
the trace must stay device-free); matching on the allocating op (needs a RecordFunction callback on every op at
run time -- a per-op cost on the hot path to recover what the live check gives for free). WRITTEN 12-21 03:4x
(plan_offsets.hpp/.cpp, cuda_arena.cpp, http_server.cpp); the next shadow reading must show moss_vae_decode's 834
conflicts become a few `unplanned` per reduction and 0 conflicts, and the same for h3_text_encode (resize_) and
moss_dit_sample (sub/mul, sites 1469/1472) if theirs are the same kind.
AUDIT 994ae38c (Sonnet, 12-21 03:5x): undo state, retry protocol (r.unserved), shadow and to_end paths, counters,
thread safety verified OK. FOUND (MEDIUM): a site live because the run keeps an instance past its program would be
unmatched again on every later same-size allocation -- the cursor stuck there (unreachable beyond kWindow) and no
defect said. FIXED: unmatch() refuses (returns false) when the same site was put back just before with no match
kept since; the caller counts a CONFLICT (the defect, raised as before) and the cursor goes on. A workspace's
pattern (unmatched once, then the planned instance takes the site cleanly) is unplanned; a site live twice running
is a conflict. `held_back_` is cleared by any walk and by the next match when the last was kept. LOW (stale
comments in cuda_arena.hpp/.cpp naming live ranges as conflicts): FIXED. LOW (matched()/skipped() briefly high to
another thread between match and unmatch): accepted -- the report reads them on the stage thread or under the
arena lock. NIT (undo record built before the to_end branch, invalid there): kept, it is the one record point.
AUDIT 247ff6a0 (Sonnet, 12-21 04:0x): FOUND (MEDIUM, confirmed by trace) the fix above wrong -- two workspaces of
one size back to back (two reductions' semaphores while the first output lives) take the same site twice running,
and the refusal turned the second into a false conflict and the cursor one site late again, the cascade 9h' ends.
"Live twice running" cannot tell a workspace from a kept instance. REVERTED to 994ae38c's rule, and the first
audit's MEDIUM re-read: the "stuck" cursor holds back only allocations of that one size (any other size's match
moves it past the site, so kWindow is never exhausted by it), each one so held is the pool's AND counted
(`unplanned`, run_only, run_only_peak -- what 9f(B)'s admission funds), never placed over a live range. So a kept
instance costs the same as a workspace -- pool bytes, counted -- and no defect is hidden: the measure of a run not
following its plan is `unplanned` and run_only per op, read in every shadow reading. `conflicts` means only a range
past the region's end. LOW (stale comments): fixed with the revert.
AUDIT 065a45f2 (Sonnet, 12-21 04:1x): FOUND (MEDIUM) the "only same-size allocations wait" argument incomplete --
a loop whose passes all make size X, a pass-0 instance kept past its pass: every later pass's X matches that site,
finds it live and is unmatched, the whole loop pool-served, region coverage lost where the old rule advanced; and
(MEDIUM) such a kept instance -- a real run/program divergence -- shown only as `unplanned`, no defect said. The
discriminator is WHO holds the range: a workspace meets ANOTHER site's live instance (365 placed, 364's output
holds it); a kept instance is the placed site's OWN earlier instance. DECISION 9h'' (final): the region's live map
holds each sub-span's site (StageRegion::LiveRange{bytes, site}); a live meet held by the placed site's own
instance is a CONFLICT (a defect, said, the cursor goes on: the old rule, right for this case); held by another
site's, UNPLANNED (unmatched, the cursor kept). The holder is read from the live map itself (StageRegion::met), which
also replaces the report's per-conflict scan of region_spans_/shadow_spans_ and the held-at-end scan of both span
maps (one source for both: duplication removed). Remaining limit, recorded: a kept instance held by ANOTHER site
(the run keeping 364 past 365's making) still reads as unplanned -- by size and range alone it is a workspace's
picture exactly; its cost is pool bytes, counted per op (unplanned, run_only, run_only_peak). LOW F3 (a workspace
of a size whose planned range is free consumes the planned instance): a design limit of size matching, unchanged
by 9h' and safe by the live check; LOW F4 stale comments: fixed (first_conflict's comment).
AUDIT 0ebe7326 (Sonnet, 12-21 04:2x): no defect. LOW 1 (a same-size workspace meeting the placed site's own kept
instance now reads as a conflict and moves the cursor on): ACCEPTED, recorded -- it needs two divergences at once (a
kept instance AND a workspace of exactly its size matched to it), and the conflict it says is real (the kept
instance); keying "own earlier instance" on the walk's pass instead would not tell them apart either. LOW 2
(unmatch() could do nothing yet the allocation counted unplanned): FIXED, unmatch() returns whether it undid, and
false counts a conflict. NITs (two loose comments; a ternary mixing iterator and const_iterator): FIXED.
**9h'' SHADOW READING (12-21 03:38-04:0x, glucose on d7ce7ab2):** moss_vae_decode 5 runs (7,439 and 19,789
matched): 0 conflicts, 0 unplanned, 0 lost -- but none of the 7,709-matched shape that conflicted 834 times ran in
the window: (c5) NOT yet proven. moss_text_encode, moss_init_latent, gemma4_vision: 0/0. REGRESSION, moss_dit_sample
(5 runs): matched ~46k (was ~65k), unplanned 16-24k, conflicts 8-17 (first: site 1571 sub held by its own earlier
instance). Cause: a site held by ANOTHER site's instance the run keeps past its program (the 9.6 sub/mul pair,
1469/1472: the sampler's carried tensor) is unmatched for every later allocation of its size -- the cursor held
there for the stage; the matches of other sizes between them never let a "twice running" test see it. FIX (9h'''):
the cursor keeps the site last put back (held_back_) until an instance OF THAT SITE is kept or a walk (loop, pass,
end) -- not cleared by other sites' matches; that site met live again is a kept instance: unmatch() refuses, a
conflict, the cursor goes on (the pre-9h' behaviour, right for this case). A workspace (put back once, then its
planned instance kept on that site) is unplanned as before. Back-to-back same-size workspaces before the planned
instance would read as one conflict and the cursor one site late (audit 247ff6a0's case): accepted, as it needs two
reductions between an output and its planned neighbour, which no measured body shows, while the opposite costs
24,000 pool allocations per run. WRITTEN 12-21 04:1x.
AUDIT 8774fbdb (Sonnet, 12-21 04:2x): FOUND (MEDIUM x2, confirmed by trace) a hold keyed by SITE misses both real
shapes -- two blocked sites of different sizes overwrite the one held_back_ in turn (ping-pong, each unmatched
forever), and a kept match of another size past the held site moves the cursor beyond it, so the next same-size
site (S', blocked by the same carried tensor) reads fresh. What repeats is not the site but the BLOCKING INSTANCE.
REWRITTEN (9h''', final): the mark lives on the live sub-span itself (StageRegion::LiveRange::put_back): the first
match a live instance holds is put back (unplanned) and marks it; any later match it holds is a conflict, the
cursor on. Freed, the instance and its mark go; a new instance at that offset starts clean. The cursor's
held_back_ is removed (no state in the cursor for it; unmatch() is again only the undo). Traced: a workspace (out1
holds ws -> put back, marked; out1 freed; out2 kept) unplanned once; a carried tensor H blocking S, S', S''...
across any interleaving: the first unplanned, every later one a conflict and the cursor on -- the pre-9h' count
for that case, the defect said; back-to-back same-size workspaces under one output: one unplanned, one conflict
(accepted, as recorded). LOW 3 (a same-site conflict cleared the hold) and the NITs: gone with held_back_.
AUDIT 50e3fe9f (Sonnet, 12-21 04:3x; GCC 16.1.1 checked: an aggregate's trailing member with a default
initializer raises no -Wmissing-field-initializers): FOUND (MEDIUM, confirmed by trace) the counts right but the
WALK one site late -- a carried tensor H's first block is put back (it cannot yet be told from a workspace), so the
planned instance S it really was leaves the cursor before S; the second allocation (really S') takes S, meets H
(marked) and the cursor steps on to S': every later one of the size a site late until a walk. FIXED: the mark is
three-state (LiveRange::PutBack none/once/owed); Arena::match_region_locked_ takes the cursor's match, and when an
instance put back ONCE holds it, the put-back is known to have been the planned instance: a conflict (said), the
mark OWED, and the cursor matched again -- this allocation takes the next site, the one it is, so the walk is back
in step; an OWED instance holding a later match is a plain conflict (the cursor on), never re-matched again. The
count/report text is one helper (StageRegion::note_met) for both paths (duplication removed). LOW (one holder of
several a range straddles marked): accepted -- bounded to one extra unplanned per overlapped range. LOW (a second
workspace under one output, of either size, reads as a conflict and now re-matches one site on): accepted as
recorded for back-to-back workspaces; the measured bodies show none. NIT (unmatch()'s header comment): it says
what unmatch() does; the put-back rule is the arena's (match_region_locked_'s comment).
AUDIT 7d3e6875 (Sonnet, 12-21 04:4x): no CRITICAL/HIGH. MEDIUM (confirmed): two same-size workspaces back to back
under one live output now leave the walk TWO sites ahead (the second re-matches), where 50e3fe9f left it one --
ACCEPTED with the corrected figure: at the second match a carried tensor and a second workspace are the same
picture (same site, same holder, state once); the only difference shows later (the output freed, or not), and the
measured bodies have thousands of the first (moss_dit_sample's carried sub/mul) and none of the second; the walk
resynchronises at the next pass or loop either way, and every placement stays checked. LOW (a re-matched
allocation counted a conflict twice if its re-match is held too; the cursor's matched() keeps the passed site):
DOCUMENTED at StageRunCounts::conflicts and unmatch() -- the report uses the region's own counts.matched, never the
cursor's. LOW (stale comments, cuda_arena.cpp and plan_offsets.hpp): FIXED. LOW (straddled holders): accepted, as
recorded. NIT (note_met's local `met` shadowing StageRegion::met): renamed holder_text.
**9h''' SHADOW READING (12-21 04:12-04:4x, glucose on 7d3e6875):** moss_vae_decode 6 runs (14,849-32,152 matched),
moss_text_encode, gemma4_vision, rrdb: 0 conflicts, 0 unplanned. moss_dit_sample 3 runs: matched ~47k (pre-9h'
~65k), CONFLICTS ~26,000 (pre-9h' ~10,900), unplanned ~70; moss_dit_sample_hires: 10,056 conflicts; moss_hires_
encode 335 (first: site 17 meets site 16, 512 bytes -- the reduction shape again). The put-back/owed bookkeeping
re-matches on every first block of a kept instance, and MOSS's carried tensors (first: 1549's 84 MB range met by
1526's 42 MB sub, another size) overlap several planned sites each: every re-match consumes a site the run's real
instance then misses -- the walk falls further behind, not back in step. FOUR rules (9h', the twice-running site,
the held site, put-back/owed) each traded one case for another: the discriminator was wrong, not its bookkeeping.
DECISION 9h''' (final, replacing all of them): the fact Reduce.cuh fixes -- a kernel's workspace is allocated
RIGHT AFTER its op's output, while that output lives -- is the discriminator: a matched range held by the region's
LATEST placement (another site's) is a workspace, unmatched (`unplanned`); held by any OLDER instance (or the placed
site's own), a conflict and the cursor on -- exactly the pre-9h' rule for every kept-instance case, so MOSS's
carried tensors cost what they did, while the workspace case is fixed. Each LiveRange holds its placement number
(StageRegion::placements counts them: the served sub-span, the making path, the shadow placement); no state in the
cursor, no marks, no re-match: match_region_locked_ and PutBack are removed. A workspace whose output was not placed
(run-only) meets no live range at all and is matched as before (audit 994ae38c F3's design limit). WRITTEN 12-21
04:5x; the next reading must show moss_dit_sample back at ~65k matched / ~11k conflicts and moss_hires_encode's 335
(and, when it runs, the 7,709-matched moss_vae_decode shape's 834) gone to a few unplanned.
AUDIT a7f43446 (Sonnet, 12-21 05:0x): no CRITICAL/HIGH; shadow ordering verified (the output's shadow placement is
recorded under mu_ in the same allocate call, before the workspace's allocation reaches the region branch).
MEDIUM: a latest placement the run keeps past its program would put back EVERY same-size match it holds, unbounded
(placements only move on a placement). FIXED: one put-back per SIZE per latest placement (StageRegion::put_back_at,
put_back_sizes, cleared at a new placement) -- Reduce.cuh makes each of its workspaces (buffer, semaphores,
accumulation buffer) once per op, each its own size, so a second of a size under one output is a kept instance's: a
conflict, the cursor on. LOW (the stale 9h'' comment above the region branch) and NIT (unmatch()'s two overlapping
comments): FIXED. NIT (placements/counts.matched increment order): as is -- not a defect.
AUDIT 22ff6991 (Sonnet, 12-21 05:1x): no CRITICAL/HIGH; mutex coverage of the region (pmr resource shared with
live/fenced) verified. LOW (a size recorded even when unmatch() refused): FIXED -- room reserved first, the size
recorded only for a put-back made. LOW (two reductions in one op with equal-sized workspaces under one output: the
second a conflict, the cursor one site on): ACCEPTED as the design limit, bounded to one per size per placement and
then the pre-9h' behaviour. NITs (an orphaned comment line; "cleared at a new placement" said of a lazy clear):
FIXED.
**9h''' SHADOW READING (12-21 04:24-05:0x, glucose on 57587bd3, its own log only):** moss_dit_sample 6 runs
(33-49k matched, 7.6-23.7k conflicts, 0 unplanned: the pre-9h' picture per shape -- the rule is neutral there, its
conflicts are MOSS's kept carried tensors, item (c5b) below); H3 (vae_decode 631,787 matched, dit_sample 81,211,
image_encode, audio_decode): 0 conflicts; h3_text_encode 1 conflict + 1 unplanned. moss_vae_decode's 7,709 shape
RAN: 831 conflicts, 27 unplanned -- so Reduce.cuh's workspaces explain 27, not the 834. The first conflict still
365 meets 364 -- but 364 NOT the latest placement: something was placed between the output (364) and the
semaphores. **(c5) CAUSE, CORRECTED (LibTorch 2.13 ATen/native/ReduceOpsUtils.h:204-207, make_reduction):** a
reduction asked for an output dtype its input does not have (group_stats: deviation fp32, .sum(..., kDouble)) runs
`TensorIterator::reduce_op(viewed_result, self.to(in_dtype))` -- a COPY OF THE WHOLE STRIP in fp64, inside the
structured kernel's impl, after the output exists. Meta runs only the meta function, so the program never has it;
in the run it matches a planned site of its size (placed: the new latest placement), then Reduce.cuh's semaphores
meet the older 364 -- a conflict, the walk on, every later 512 of the body late. Twice per strip (sum, squares).
(The lowp-to-fp32 case on CUDA -- bf16/half input, fp32 output -- is special-cased in the kernel, no copy: h3_veda,
h3_vdn's dtype'd reductions are that case.) FIX AT THE SOURCE (not the cursor: the program must be the run's
order): group_stats converts each strip to fp64 ONCE, explicitly, where the trace sees it
(`grouped.to(kDouble).sub_(shift)`), then reduces with no dtype argument -- one fp64 copy per strip instead of two
hidden ones (less memory, less traffic), and the deviations exact in fp64 instead of fp32. Search of every
reduction with a dtype argument in src/ and include/: row_streaming.hpp's two were the only fp32->fp64 ones in
traced stage code (gemma4_model.cpp:198's int32 sum is load-time packing, not traced; train_optimizer sums then
casts a scalar). WRITTEN 12-21 05:0x; the next reading must show moss_vae_decode's 7,709 shape, moss_init_latent's
372 and moss_hires_encode's 335 (all 512-byte site-pair conflicts: group_stats) at 0 conflicts.
AUDIT 26d04365 (Sonnet, 12-21 05:1x): no CRITICAL/HIGH/MEDIUM; the make_reduction claim verified in the header;
no aliasing (the strip is fp32 by the function's check, so .to(kDouble) always makes a new tensor). LOW (sub_ of
the fp32 shift from the fp64 deviations: a mixed-dtype op, a possible promote copy of the shift per strip): FIXED --
the shift is now the first fp64 strip's mean, sum/squares take the deviation's options, every op in the loop on one
dtype, and the final mean adds the shift in fp64 before the one cast to fp32 (exact where it was rounded). NITs
(the doc comment still described fp32 deviations; the design text's "one copy instead of two" omitted the fp32
deviation also removed -- per strip before: an fp32 deviation plus two hidden fp64 copies, three allocations and
~3 fp32-units peak; now one fp64 copy, ~2 units): FIXED.
**GROUP_STATS FIX READING (12-21 04:35-05:1x, glucose on 44fb45d1, its own log):** moss_vae_decode 5 runs at the
19,789-matched shape: 0 conflicts and run_only 611 per run (5,667 on every earlier build: the two hidden fp64 strip
copies were run-only allocations the plan never had -- ~5,000 pool allocations per run gone). The 7,709 shape
(834 conflicts) and moss_init_latent's 5,262 shape (372) did not run in the window: their 0 is still owed. LTX:
ltx_dit_sample 190,194 matched / 0 conflicts, text_encode, vae_decode, connect 0; ltx_image_encode 43 conflicts in
one run (first: site 6 cat meets site 4 empty_strided, 5.6 MB) -- item (c5c), below. moss_dit_sample: unchanged
(~23k conflicts per run): (c5b).
**(c5b) OPEN, READING 1 (12-21 05:2x, plan_eval_bench --sites 1469,1472 on a stored moss_dit_sample key; code
read):** both sites sit in the sampler step body (body 5, ops 106/113 of 126): `alloc 1469; alloc 1470; alloc
1471; free 1471, 1470, 1469; alloc 1472` -- the program frees 1469 before 1472, the run holds it past 1472's making
(a placement older than the latest: a conflict, not a workspace). The step's data-dependent work is MOSS's
First-Block-Cache (moss_dit.cpp:584-600, fbcache.hpp/.cpp): per step and branch, block 0 then decide_skip(); a
skipped step adds forecast(step, order) (Taylor/Newton from hist_r[0..2]) and runs no blocks 1..N-1; a computed
one runs them and push_computed(residual - after_first) rotates the history. The Meta trace (decide_skip on meta,
fbcache.cpp:69-77) traces BOTH: the forecast's temporaries, then the compute path with its push. The run makes
ONE of them per step, so (i) a computed step lacks the forecast's planned instances (skipped by the walk, fine)
and (ii) a skipped step makes no push: the history tensors (each a whole activation) live past their planned free
(the program rotates them every step), the "kept instances" the conflicts name; with warmup 6 and max_consec_skips
1 roughly every other middle step skips. NEXT: (1) name sites 1466-1477 by maker on a fresh trace (whether 1469 is
push_computed's `residual - after_first` and 1472 forecast's `d01 * (t - s0)`), (2) the fix in the model's code, not
the cursor: the history as a fixed ring (three [L, D] buffers made at the first computed step, written with copy_),
so its lifetime is the sampling's whatever the skip pattern -- the program then plans it as one long-lived
instance each, and every skip pattern is the same program; research the ring against TaylorSeer/FORA reference
implementations (they keep the history as a list of tensors) before writing it.
**(c5b) FIX WRITTEN (12-21 06:5x, one shared design for all four First-Block-Cache users: MOSS, H3, LTX, Anima/Cosmos;
research: TaylorSeer, Liu et al., ICCV 2025, arXiv 2503.06923 / github.com/Shenyi-Z/TaylorSeer -- forecasting by
finite differences of cached features, its reference keeps them as a per-step list; HiCache arXiv 2508.16984, a
Hermite basis for the same forecast, noted, not taken: a quality change, not this item's; XLA's buffer assignment
aliases a while loop's carried state in place and lets mutually exclusive conditional branches share buffers --
openxla.org/xla/aliasing and the TensorFlow copy-insertion commit on conditional branches -- the model followed):**
the step's data-dependent branch is made allocation-identical up to the stack, and the stack's absence is said to
the cursor. (1) Each branch's state is ONE tensor [1 + kept, n], made at the branch's first forward (step 0, a
computed step in plan and run alike), written in place ever after: row 0 the skip baseline (was a retained
first-residual tensor, swapped per computed step), rows 1.. a ring of the last kept = order+1 computed residuals
(was hist_r[3], a list rotated per computed step -- the instances the conflicts named, kept past their planned
free on every skipped step). (2) The forecast is the Newton polynomial through the kept steps in its Lagrange form,
target.add_(r_i, L_i(step)) per kept residual: no allocation (the Newton form's d01, f, d12, d012 were whole
activations; the meta branch that traced them inside decide_skip is gone). Same polynomial, same nodes; fewer
roundings in fp32 (MOSS), comparable in bf16. (3) A computed step writes its residual straight into the ring's
oldest row (at::sub_out; MOSS holds the stack's input in that row instead of a clone, its after_first copy gone),
then commit() rotates an index. (4) A skipped step calls skip_blocks() (block_prefetcher: the "blocks" plan repeat
with 0 passes): the cursor enters the planned [1,N) walk with no passes and steps past it to the step's later
allocations (final norm, projection, the uncond forward), which it used to leave run-only because its scan stops
at a Loop op. Files: fbcache.hpp/.cpp, block_prefetcher.hpp/.cpp, moss_dit.cpp, minimax_h3_dit.cpp, ltx_dit.cpp,
cosmos_dit.cpp, moss_pipeline.cpp (comment). A shape that changes within a branch throws (view/narrow), a dtype
mismatch between forecast target and history throws: no silent path. Known, accepted: a run whose uncond branch
starts mid-sampling (MOSS's cfg interval) makes that branch's state at a middle pass, run-only (the pool's) --
never a conflict. NEXT: audit (background), build, glucose restart, shadow reading of moss_dit_sample: conflicts
expected ~0, run_only to fall by the skipped steps' tail allocations. AUDIT (f9d44b90, sonnet): no correctness finding in the ring,
the weights or the cursor's 0-pass walk. HIGH: the commit alone did not build (at::sub_out takes its output by
reference; three rvalue views): FIXED d648d996. LOW F3 (MOSS held block 0's input copy through the stack): FIXED,
scoped to the decision. LOW F4 (a branch's later forward of another size threw a raw view error): FIXED, an explicit
logic_error naming both. LOW F2 (up to three roundings into a bf16 target): ACCEPTED, recorded in fbcache.hpp. NIT
F5 (H3's stale budget comment): FIXED. NIT docs/cuda_allocator_design.md: historical, left.
**(c5b) READING 2 (12-21 06:38-06:40, glucose on 004e5430, three runs of one 30-step MOSS job, its own log):**
moss_dit_sample matched 73,103 (was ~49k), run_only 2,551 (was ~26k), conflicts 5 (was ~23k) per run, identical in all
three; the 6,300-run-only no-plan_repeat path unchanged (a separate run of the op). moss_vae_decode's 7,439 shape:
run_only 231 (was 2,127), 0 conflicts. FIXED in substance; 5 conflicts left, item (c5b'): first
`site 1464 aten::empty (11.8 MB, body 5 op 94: after the uncond forward's blocks walk, the final norm's output by
size: 1,920 image tokens x 3,072 x bf16) meets site 178 aten::sub (27.5 MB, body 5 op 37: the cond forward's first
residual, residual - before, [2,236 tokens x 3,072] fp32; the program frees it at op 39)`. Each run makes one skip
(the uncond forward at step 14; step 15's uncond is railed by max_consec_skips 1). The report did not say WHERE the
walk stood, so it now does: first_conflict ends with the cursor's position (each open loop's name, run pass / run
count -> planned pass, then body and op) and the holder's distance in placements (cuda_arena note_met,
StageCursor::position_text, Frame::pass). NEXT: the reading with the position names the step and op; fix there.
**(c5b') READING 3 (12-21 06:46-06:48, 49abc116, four planned runs at two shapes):** every first conflict at
`sampler_steps 0/30->0 body 5 next op 95`: STEP 0 only, the uncond forward's final-norm output (1464, op 94) on the cond
forward's first residual (178, op 37; the program frees it at op 39), "placed 124 before". 5 per run at both shapes
(1,920 and 4,096 image tokens). Step 0 is where each branch's FBCache state is made (179 cond, 263 uncond, in
decide_skip). The holder's own position is now kept with every live range (LiveRange::where: pass, body, next op at
its placement; StageCursor::Where) and said in the report, to tell whether the run's 178 instance is the cond's
first residual or a later allocation matched to it. ALSO: moss_vae_decode at a new shape (6,425 matched) 1,001
conflicts + 1 unplanned in one run, first `site 10 aten::empty +512 meets site 3 aten::mul +983,040, placed 1 before;
at body 0 next op 15` (root body, its start): item (c5d), read next.
**(c5b') READING 4 (12-21 06:54-06:59, bd4a0fe7):** the holder IS the cond forward's step-0 first residual: `site 178
... placed 124 before at pass 0 body 5 next op 38` (matched at op 37), alive at op 94 where the program freed it at
op 39. The arena's free paths retire a range at its block's free (free_pool_block_locked_ -> shadow_forget_locked_),
so the run's tensor itself outlives the program's free at step 0 only. A second config (a 40-step job) showed the
same class at scale: 11,685 conflicts, `site 162 aten::sub +26.1 MB meets site 122 aten::empty_strided +1,024 placed
at pass 0 body 5 op 0` -- a 1 KiB tensor made at the step's start outlives its planned free (the old build showed
the same signature, 12,183: pre-existing, not this change's). Audit of bd4a0fe7: LOW (the holder's op was
next-op, the cursor's unplanned op the matched one): FIXED 0c786fd0, the holder's matched op said as `op`; NITs
accepted. NEXT (running): the designed run-vs-plan capture (13.1: plan_trace_dir for one boot on glucose, marker line,
trap cleanup) -- the plan trace walks step 0 whole, so the run's step-0 free order is compared with the trace's
(plan_vs_run.py and the sites' frees), naming what keeps each tensor alive.
**(c5b') READING 5 (12-21 07:04-07:06, the capture: plan_trace_dir for one boot, cleaned up; 0c786fd0; traces kept in
logs/plan_traces_c5b):** the run does NOT keep the tensor. Plan trace against run trace at step 0, both jobs (2,142
and 4,411 tokens): the cond's first residual (aten::sub [T,3072] fp32) is made, then the FBCache state ([3, T*3072]),
then freed -- 2 events later on both sides, and the step-0 sequence is the plan's size for size and free for free
(scratchpad stepzero.py: the n-th allocation of a size, aligned by the plan's maker). So the conflict is the CURSOR's:
the 46-conflict job's first says the run was inside block 0's walk (`blocks 0/1->0 body 10 next op 16`) two
placements after a match at op 37, which the program reaches only after that walk -- an earlier allocation of the
residual's size (the `before` clone, op 35, or the residual itself) took op 37's slot. To see every match, the run
trace now carries one line per matched allocation after its a-line: `m<kind> <site> <pass>.<body>.<op>` (kind p
placed, c conflict, u unplanned, f fenced, s another stream; StageRegion::trace_*; unnote drops it with its
allocation; the trace readers skip it). NEXT: a capture with m-lines; the first misplaced match names the cause.
**(c5b') READING 6 -- CAUSE FOUND AND FIXED (12-21 07:13-07:22, capture 2 with m-lines, 7 planned runs; traces in
logs/plan_traces_c5b):** in every 5- and 46-conflict run the step's FIRST allocation of the residual's size -- the
residual itself, `fb::empty({tokens, dim})`, made before block 0 -- carries `mp 178 0.5.37`: the cursor gave it op
37, the slot of the first residual made AFTER block 0's walk, and the step's earlier allocations no match at all.
So at step 0 the cursor already stood past op 36 (block 0's walk) before the forward began: a "blocks" walk of the
run's had been taken for it. The walk: MOSS's text embedder (2 blocks, `run_blocks`, moss_dit.cpp embed_text). A
plan's trace embedded every prompt up front, before the step loop (moss_pipeline.cpp's `if (meta)` block: the
root's two 2-pass "blocks" loops); a RUN embedded each prompt lazily, at its first use -- inside step 0's forward,
a walk the step body does not have. walk_loop took the next "blocks" loop (op 36, block 0's) for it, and every
residual-sized match after slid one instance: the `before` clone on op 37's first residual (alive through block
0: the 46-conflict signature, `blocks 0/1->0 body 10`), the first residual on the uncond's (the 5-conflict one).
FIX (moss_pipeline.cpp): ONE rule for run and trace -- every prompt the walk embeds is embedded up front, before
either sampler (the distilled 8-step one embedded lazily too), each embedding living for the stage as before. The
set is now the walk's exactly, in both: a scheduled branch embeds its schedule's prompts, never the prompt as
written (the trace embedded that too: it is never used, `pick`), and the negative only where a step guides
(any_guided_step; the trace's predicate was cfg != 1, which priced a negative no step uses). The guidance
computation moved up to serve it (sig, cfg, guided, settings, any_guided_step: unchanged). NEXT: build, glucose,
moss_dit_sample conflicts expected 0 at both signatures. AUDIT (d10e1b6f, sonnet): no finding above LOW. LOW-1 (the
distilled walk takes min(schedule steps, its step codes): scheduled prompts past it were embedded unused) and LOW-3
(the negative's up-front predicate and the run's per-step one were two copies that could drift): FIXED together --
`embed_walk(walked, guides)` embeds exactly what a walk of `walked` steps asks for (pick / composed_at per step, the
negative where `guides(step)`), called by each sampler before its loop with its own walk (the distilled one with
its clamped steps and no negative; the release one with sig's steps); the interval test is ONE function,
MossSettings::guides_step(index, steps), used by the release walk's `guides` (any_guided_step, the run's
apply_cfg, the embedding) and by denoise_forwards (a third copy before). LOW-2 (a distilled request with references
embedded before its rejection): FIXED, the release sampler's schedule and guidance are computed in its own section
again, and no embedding precedes either rejection. NITs: the stray line went with the move. AUDIT (61314978, sonnet): MEDIUM -- the
meta replay's `unreached` (the prompts it forwards once at its first step, so the plan holds their geometry) still
listed every schedule entry, outside embed_walk's rule: under a narrowed [moss] cfg_interval a scheduled negative
entry picked only on unguided steps was embedded (a text walk inside the step loop again) and forwarded (a forward
the run never makes); LOW -- the distilled replay listed entries past its clamped steps. FIXED: `unreached(entries,
fallback, walked, full, uses)` is embed_walk's set less the replay's -- the full walk's steps (`full`), of them the
ones `uses` names (every step for a branch, `guided_step` for the negative) -- one rule for embedding and replay.
NIT (a sampler evaluating at the last, zero sigma would ask for a step not walked): none does (Euler/Heun/DPM++
guard sigma_next == 0, UniPC the terminal step, ER-SDE returns the denoised), noted at walk_steps. AUDIT (3f36550b,
sonnet): MEDIUM -- the replay runs the negative on every pass it walks (to hold its peak) and picked its prompt by
the PASS's index: under a narrowed interval with a scheduled negative, a prompt of an unguided step -- one the run
never forwards, not embedded -- embedded inside the loop. FIXED with one representation: a branch's walk is the
LIST of the full walk's steps it runs at (`every(n)` for the branches, `negative_walk` = the guided steps); the
replay's pass i stands for step `at(walk, i)` of it (its last past its end), so the replay's negative uses the
prompts of steps the run guides; embed_walk(walk, negative_walk), the replay's picks and unreached(entries,
fallback, walked, walk) all read the same lists; any_guided_step is `!negative_walk.empty()`. AUDIT (a40da804, sonnet): no finding
above LOW; every conditioning() after embed_walk proven to hit an embedded slot, in run and replay, both samplers.
LOW (at() on an empty walk threw out_of_range, guarded only by its callers): FIXED, an explicit logic_error naming
it. LOW (the embedding order is now the branches' then the negative's): run and trace share it; a new build id empties
the plan store, so no older program is matched against it -- no action. NIT (stale comment at composed_schedule):
FIXED. NIT (moss_pipeline.cpp lines over 120 columns): pre-existing, not this work's lines -- left.
**(c5b) and (c5b') CLOSED -- READING 7 (12-21 07:34-07:49, glucose on a40da804, its own log): moss_dit_sample 4
planned runs at four shapes: matched 59,216 / 71,969 / 73,180 / 74,391, run_only 28 / 22 / 22 / 22, conflicts 0,
unplanned 0, lost 0.** Against this morning's build (44fb45d1): ~49k matched, ~26k run-only, ~23k conflicts a run.
The same boot: moss_text_encode, moss_vae_decode (19,789 and 7,439 shapes), moss_init_latent, h3_dit_sample
(131,870 and 48,383 matched), h3_vae_decode (1,053,789), h3_image_encode: 0 conflicts. Left, already items: the
6,300-run-only moss_dit_sample path (no plan_repeat: with the h3_audio_decode no-match, below), h3_text_encode's one
conflict + one unplanned (`site 3239 aten::resize_ +512 meets site 3236 aten::resize_ +512, placed 1 before`: two
512-byte resize_ instances in one root body, read next), (c5c), (c5d).
**(c7) OPEN, READING 1 (12-21 07:5x; capture 2's h3_text_encode traces, job 35701127, with m-lines):** the conflict's
512-byte `resize_` sites are `torch::arange`'s (Meta makes an empty int64 and resizes it: [2], [37], [27], ...): the
vision tower's 2D rope indices (minimax_h3_text.cpp:257-263, `ar(grid_h / m)`, `ar(m)`). The run's m-lines: `mp 3230`
(op 4492), then ~16 allocations with no match -- the language model's 999-token addmm (999x4608 x 4608x5120, 4 x 999
= 3,996 tokens) and its neighbours, which the PLAN makes ~2,800 trace lines later -- then `mp 3231/3232/3236`, `mu
3239`, `mc 3239`: five arange instances made back to back with no free between, where the program frees each pair.
So in the run the language model's work lands BETWEEN two of the vision rope's aranges: the stage's allocations do
not come in its program's order. Same class as h3_text_encode's standing ~1,150 skipped / ~1,159 run-only a run.
Lead: either a second thread allocating in the stage's execution pool (other_thread counts only the region branch's)
or an order the trace takes differently. NEXT: the run trace's thread (one line kind per thread would show it), and
the text encoder's stage code between the vision tower and the language model.
**(c7) READING 2 (same traces, code read):** NOT a second thread, NOT a run-order difference. The encoder is strictly
sequential (minimax_h3_text.cpp encode(): vision tower -> pieces -> cats -> mrope -> LLM). The run-only allocations
between `mp 3230` and `mp 3231` are the run's text-piece embeddings and cats -- [6,5120] int8 / fp32 / 512-byte scale
/ mul / bf16, [1,5120] twice, [359,5120], the 13,987,840-byte cat, three 10,229,760-byte deepstack cats -- which the
PLAN TRACE MAKES IN THE SAME ORDER (trace allocations 2288-2311, before the mrope's aranges 2312-2325). The run's
sizes equal the trace's; what differs is the cursor's walk: the run's small 512-byte allocations (each piece's
[n,1] scale, the aranges) matched LATER 512-byte planned ops within the window (first same-size match), passing the
pieces' planned instances, which then found nothing ahead -- run-only -- and the next 512s landed on mrope aranges
still held: the conflict. The greedy first-same-size rule is fragile where one size (512: every scalar-ish tensor)
dominates. NEXT: what made the FIRST 512 match ahead (the op the run made that the trace did not, or vice versa,
just before 4451), then the rule: a match that skips planned instances of other sizes whose own run allocations
follow could prefer... -- to be designed from the first divergence, not guessed.
**(c7) READING 3 -- CAUSE FOUND AND FIXED (12-21 08:3x, the same traces):** a sequence diff of the run's
allocation sizes against the plan trace's (difflib over the 512-aligned sizes, zero-byte trace allocations dropped:
the cursor skips those too) -- 5,224 allocations EQUAL, in order, and the run's 7 extra: three 512-byte ones at the
text pieces' embeddings (run allocations 1878, 1884, 1890) and 3,072 / 16,896 / 8,192 / 11,264 bytes -- every one an
upload of prepared host data (`transfer_prepared_tensor`: the pieces' ids, the positions, the mask, the tags). In a
plan's trace those sources are Meta tensors already there (`source.device() == device` returns it): the trace makes
no allocation; the run uploads into the stage's execution pool. Each 512-byte id upload took a LATER 512-byte planned
instance (the m-lines' `mp 3205 / 3215 / 3229`), passing the planned instances between -- the cascade of reading 2.
FIRST FIX WRITTEN AND WITHDRAWN (da822025, never built into a burrow): a global `plan::StageInputScope` around every
host-to-device upload, never matched. AUDIT (sonnet), HIGH, correct: many traces hand transfer_prepared_tensor a CPU
host tensor, whose `.to(meta)` IS a traced allocation (aten::_to_copy, plan_rules.cpp:1129) -- the sampler's noise
(sampler.cpp randn_like_gen), host_rgb_to_unit, make_size_cond, the SDXL ids and emphasis weights, MOSS's
`meta ? t.to(device) : transfer` sites: excluding their run uploads would have skipped planned instances in every
one of those stages, the drift moved, not removed. Whether a trace allocates is decided by WHAT THE TRACE PASSES (a
Meta phantom or a CPU tensor), per call site; no run-side rule can know it. Reverted. THE FIX: per site, with the
mechanism the plan system already has -- where a trace passes a Meta phantom for host data, the site uses
fb::prepared_input (its trace side meta_input, a program allocation; its run side the upload, matched). H3's text
encoder is that site: its prepared text is built at the job's symbols OUTSIDE the trace scope (h3_resource_plan.cpp
plan_input, the model loaded on Meta), and four uploads took it -- the image patches, each piece's ids, the visual
mask, the tags -- now `upload(...)` = fb::prepared_input(host, device_, fb::shape(host)) (minimax_h3_text.cpp
encode()). Its position ids (`position_ids.to(kFloat32)`: a traced fp32 allocation of the upload's size) and the
vision tower's re-transfer of patches already on the card (a no-op on both sides) were already alike. The two
smaller run-only allocations near the end (3,072 / 11,264 bytes) are read at the next capture if they remain.
SWEEP OWED: every stage's transfer_prepared_tensor call whose trace source is a Meta phantom (the audit's list:
the H3 prepared pieces; LTX/MOSS sites guarded by `meta ? to : transfer` are already alike).
AUDIT (bc0af6f6, sonnet): HIGH -- the positions were NOT
alike: they are fp32 already (preprocess: arange(L, kFloat32)), so the helper's `.to(kFloat32)` is a no-op and the
trace made nothing where the run uploaded (the leftover 3,072 bytes): FIXED, `upload(prepared.positions)` before
minimax_h3_mrope (its cast and transfer then no-ops both sides). MEDIUM -- the patches were cast before the upload:
`.to(dtype_)` is a traced Meta allocation but a host copy in a run, then meta_input another -- two against one (a
regression for image-conditioned jobs): FIXED, uploaded as prepared, cast on the card (two and two). LOW (the
embedding cache-hit path uploads two tensors against an arithmetic plan with no program): no trace to mismatch;
read if a hit run shows a conflict. The sweep's rule, from this: an upload matches only when the trace makes the
same allocations at the same point -- a Meta phantom passed as is makes none, a cast of one makes its own.
**(c7) READING 4 (12-21 08:41, glucose on 6f6e1499): h3_text_encode conflicts 0** (was 1 a run): the uploads' fix
holds; run_only 1,128 / skipped 1,126 remain (was 1,159 / 1,150). Their cause (capture 2's m-lines and the store's
program, plan_eval_bench --sites now printing each site's simulation): the run's FIRST 1,125 allocations match
nothing -- the encoder's load (load_llm_resident's conversion scratch: 2,621,440 / 327,680 ... the plan trace's own
first sizes, equal one for one) -- and the first match is the vision walk's (`mp 2396 0.1.0`). The program holds two
simulations in one root body: sim 0 the load (h3_resource_plan.cpp: `MetaAllocationTraceScope trace` around
model->load) and sim 1 the forward (`forward_trace`), the cursor's (its offsets are one simulation's, 9.1); the
cursor's scan passes other simulations' ops, so the run's load allocations can match nothing: run-only by
construction. OPEN DESIGN (c7'): the stage's run makes both simulations in one execution pool; either the region
covers both (offsets per simulation, the cursor walking each against its own: the load's scratch placed too), or
the cursor names another simulation's instances `other_sim` (planned, not this region's) instead of run-only --
research the plan side (how the two simulations' pools are summed in admission, 9.1) before choosing.
**(c7') READING 5 -- A CURSOR DEFECT FOUND AND FIXED (12-21 14:5x, today's boot logs):** h3_text_encode has two
run kinds. Resident (`:vision`): matched 4,104, run_only 1,126 (the load's), run_only peak ~74 MiB beside a ~471 MiB
region. STREAMED (`:vision:stream:2`): matched 0, run_only 4,174, run_only peak 525-618 MiB -- in every streamed run
today, before and after (c5f). The program's root body holds three simulations (plan-offsets: sim 0 region 96,712 MiB,
sim 1 and sim 2 471 MiB); the streamed draft names sim 2 (h3_resource_plan.cpp: forward_trace, the forward from an
empty pool), whose ops come after sims 0's and 1's thousands. StageCursor::match scanned kWindow = 64 OPS OF EVERY
SIMULATION from the cursor: from op 0 it never reached sim 2's first op, so nothing ever matched. FIX: the window
counts the served simulation's own allocations (kWindow = 32: the measured 64-op window of 12-19 held allocations and
frees alternating, about 32 allocations), another simulation's ops passed without counting (plan_offsets.cpp match;
the cost: an unmatched allocation scans past the other simulations' ops, a few thousand comparisons at most).
Expected: streamed h3_text_encode matched ~4,100, run_only ~the load's. STILL OPEN under (c7'): (i) the resident
run's load scratch (1,126 run-only) -- which simulation holds the trace's load and why the cursor's does not; (ii)
sim 0's 96,712 MiB region (live peak = region: allocations never freed -- which trace scope it is, and whether
anything reads its pool). Read with plan_eval_bench --offsets/--sites on the stored key next.
AUDIT (232ee20d, sonnet): MEDIUM -- the 12-19 measurement (plan_vs_run_resync.py, look=64 over the plan's
allocation sizes only) was 64 ALLOCATIONS, not 64 ops, so 32 halved the measured reach in allocation-dense bodies:
FIXED, kWindow = 64 of the simulation's allocations (the measured unit). MEDIUM -- the scan's Loop stop and
walk_loop's name search were not simulation-aware: sim 1 (load + forward) holds the same named layer loops as sim
2, so a streamed run would stop at, or enter, sim 1's loops: FIXED, the cursor marks each loop node its
simulation's when its bodies (nested loops' too, a fixed point) hold one of the simulation's allocations
(loop_served_); the scan stops only at its own loops, walk_loop and planned_from see only its own. MEDIUM
(PLAUSIBLE) -- the run's allocations of another simulation's part (the streamed run's load of its resident parts,
which sim 2 does not trace) now scan the cursor's first 64 own allocations and may take one of equal size: read in
the next H3 streamed reading (skipped, conflicts). LOW -- an unmatched allocation rescans past other simulations'
ops under the arena's lock: ~10k ops, tens of microseconds a call, at most tens of milliseconds a stage before its
first match (the streamed H3 text's load); accepted, read if a stage's plan_ms or start shows it. LOW -- the design
file's 12-19 window text: FIXED (9b).
AUDIT 2 (4b492efa, sonnet): no HIGH. MEDIUM -- the served-loop fixed point ran in the cursor's constructor at
every stage start, under the kept set's mutex on a kept hit (~0.3-1 ms on a MOSS DiT program): FIXED, computed once
with the offsets (mark_served_loops, StageOffsets::loop_served, counted in host_bytes); the cursor reads it. LOW --
the order comment was backwards (a nested loop's node follows its parent's): FIXED, the pass runs from the last
node, settling nested loops first. LOW -- an own loop of only zero-byte sites is passed and, entered by a run,
walked detached, as since 4b492efa: `detached` can count such loops (no allocation planned in them).
AUDIT 3 (1eeccd87, sonnet): no MEDIUM+. LOW -- the cursor's size check of loop_served could throw past the counted
`refused` path, the offsets kept: unreachable (one maker, PlanVariant's evaluation, sets it right after site_bytes)
-- the check removed, the precondition said in the header. LOW -- the doc's "now passed": FIXED (it was so since
4b492efa). NIT (no cursor unit test): owed, as above. LOW -- an
unmatched allocation's scan past other simulations' ops is unbounded under the arena's lock: accepted as above.
NIT (no unit test of the cursor): the arena-free cursor could be unit-tested on a stored program -- owed with the
plan_eval_bench --offsets replay, which walks the same code.
**(c7') READING 6 (1eeccd87, glucose 15:00-15:05 local, 112 runs, 19 ops): 0 conflicts, 0 unplanned, 0
unscoped_inputs, 0 discards.** h3_text_encode resident: matched 5,230, run_only 1, skipped 0 (was 4,104 / 1,126 /
1,126) -- the load's scratch now walked on the plan. The served-simulation window lifted every multi-simulation op:
h3_audio_decode run_only 2,220 -> 5 (its "no plan walk" item: it was this defect), SDXL denoise_base 38/78 -> 14/54
(skipped 836 -> 800), denoise_hires 64 -> 13, h3_image_encode 17 -> 6 (skipped 12 -> 0). Not yet seen on this build:
a streamed h3_text_encode run (expected matched ~5,200). Still matched 0: moss_dit_sample's 6,300 / 8,514 run_only
runs (2+2 of 11) -- the next item.
**(c7'') MOSS DiT matched-0 runs = the LoRA bake's merge (12-21 15:1x).** The moss_dit_sample run lines with
matched 0, run_only 6,300 / 8,514, loops 0 come at the `[moss-dit-plan]` line's instant, each job then has a second
line (the sampler, matched ~75,600): the merge (moss_pipeline.cpp merge_dit, then publish_merged_dit) runs in the
stage's execution pool before the first forward and retire_merge_scratch closes that pool (the sampling opens a
fresh one). By design the plan holds the larger of the merge's working set and the sampling's peak and its trace
replays a shape DiT (no merge in the program): the merge's allocations are not the program's, yet the cursor took
them as run-only. FIX, one mechanism for every "not the program's own" allocation (owner rule: generalise, not a
sibling): plan::StageInputScope becomes plan::StageAllocationScope(kind) -- Input (matched to input sites only, as
before) or OffProgram (never matched, never run-only, the cursor's retry/shadow state untouched; counted
`off_program`: StageRunCounts, the run line, GET /plan offsets.run) -- the merge and the pull-back inside
OffProgram. Files: plan_offsets.hpp/.cpp, cuda_arena.cpp, http_server.cpp, tensor_transfer.cpp, plan_access.cpp,
moss_pipeline.cpp. Expected: those lines read matched 0, run_only 0, off_program 6,300 / 8,514. (The merge's pool
counts as the stage's first region, `stages`; the sampler's region after it is the same stage's second: unchanged.)
AUDIT (7b848371, sonnet): nothing above LOW; the merge's allocations all inside the scopes (cold_load on the
stage's thread; publish's pull-back host-side), Meta planning untouched (the arena alone reads the kind), the
placeholders 26/26. LOW -- run_only_peak counts off-program blocks: the peak is the pool's live bytes beside the
region (other threads' and inputs' already) -- said in its comment. LOW -- an Input scope inside OffProgram would
have walked the cursor (innermost wins): FIXED, OffProgram is sticky. NITs (stale StageInputScope names, the pool
paths' thread test): FIXED.
**(c7') AND (c7'') CLOSED (7b848371 reading, glucose 15:11-15:20 local):** the streamed h3_text_encode run
(`:vision:stream:2`) matched 4,182, run_only 0, conflicts 0 (was matched 0 / run_only 4,174 in every streamed run);
the resident 5,230 / 1 (reading 6). The six MOSS LoRA merges: matched 0, run_only 0, off_program 6,300 / 8,514. Every
op at 0 conflicts, 0 unplanned, 0 unscoped_inputs; 0 discards. Glucose stays on this build (b87c7cf5's audit fixes
change no reachable behaviour: they go with the next build) for P3's settling window, from 15:11.
**CURSOR TEST (the audits' owed NIT, DONE 150a0be3; run 12-21 15:3x):** plan_eval_bench --offsets now walks, per
draft, a PERFECT RUN with a real StageCursor on the draft's stage offsets -- the simulation's allocations with bytes
in program order, its own loops (loop_served) entered at their counts through begin_loop / begin_pass / end_loop,
each pass on its planned body -- and requires every allocation to take its site (matched, or consumed to the
stage's end), none skipped, the cursor never lost. Run over the whole store glucose holds now (711 keys, every
family's ops; 1,448 draft walks): 0 cursor defects. Before 232ee20d/4b492efa this walk would have failed every
multi-simulation program (H3 text's streamed draft: 0 of ~4,180 taken). It is the cursor's regression test: run on
the store after any change to StageCursor or the program's layout.
AUDIT (150a0be3, sonnet) -- A CURSOR DEFECT FOUND BY READING THE TEST: 4b492efa called a loop the
simulation's only when it held one of the simulation's allocations, so a loop holding none (a zero-pass
plan_repeat, block_prefetcher's skip_blocks; a loop of zero-byte sites) was "another simulation's": the run entering
it made walk_loop look for the next served loop of its name -- latching onto a later one and jumping past every op
between (the walk never entered such loops, so it could not show it). FIXED: a loop is another simulation's only
when it holds another simulation's allocations and none of this one's with bytes (mark_served_loops: own / foreign
per loop, one pass from the last node, a child numbered before its parent refused as a logic error); a loop with
no allocation is the run's, as before 4b492efa. The walk: enters every loop that is the simulation's (alloc-free
ones too); a served loop whose count is unreadable stops that body's walk, counted `unreached`, never a cursor
miss; once per binding (not per repeat); a tally line (walks, allocations, defects, walks with no allocation,
drafts with no simulation or no offsets) and exit status 2 on any defect -- a run that walked nothing is said.
MEDIUM (accepted as scope): the walk is the IDEAL run (every planned allocation, in order, at the planned counts);
it proves the program's layout and the cursor's walk of it, not the arena's handling of a real run's deviations
(put-backs, retries, inputs arriving early, folded counts) -- those stay the readings' (conflicts, unplanned,
skipped). NIT (<memory>): FIXED.
AUDIT 2 (b22c93d1, sonnet): no HIGH. MEDIUM (PLAUSIBLE, the rule's inherent cost) -- a loop holding no
allocation cannot be attributed to a simulation, so it is every simulation's: one sitting in ANOTHER simulation's
code (a loop of frees or uses only) would stop the scan for the served one until the run's next loop -- read in the
store walk and the H3 readings (a regression shows as a matched drop / run_only rise). LOWs FIXED: the per-loop
flags read with .at (a stored variant's loop op out of range: an exception, refused, not UB); the bench catches a
throw making the offsets (counted a defect, said); exit 2 also when --offsets walked nothing; NITs (a comment's
place, include order).
**CURSOR TEST, RUN 2 (b22c93d1, 12-21 16:0x): every stored key (1,122; the store had grown since run 1) exits 0:
2,444 perfect-run walks, 716,553,225 allocations walked, 0 cursor defects, 0 walks with no allocation.** Glucose
restarted on b22c93d1 at the end of the run (1f971764's flags-with-.at go with the next build: no reachable change).
READ (plan_eval_bench --offsets/--sites on the stored key c2732ef9..., 12-21 15:0x): draft 0 (resident) serves
sim 1 -- the load AND the forward (2,726 rules, 6,145 instances; h3_resource_plan.cpp's `trace` scope), so the
load's scratch IS planned in the cursor's simulation; draft 1/2 (streamed) serve sim 2 (forward_trace: 1,326 rules,
4,745 instances). Sim 0: 915 sites, each made at the root body's first ops and freed at its last -- what the trace
makes outside its inner scopes (the plan_input text pieces, and the weights the inner scope pauses on:
allocate_h3_weight), no draft names it. So (i) is the window defect too: sim 0's 915 allocations sit at the root
body's start, the cursor's 64-op window of every simulation never passed them before the forward's first loop
moved it (walk_loop finds the loop by name with no window) -- every load allocation before that loop unmatched:
fixed by 232ee20d with the streamed case. Expected: resident run_only ~0 (was 1,126). (ii) is no defect: a
simulation no draft runs; its inputs are another simulation's than the cursor's, so the text's eight arriving
inputs are the pool's (`inputs=8`), as the MOSS decode's.
**(c5d) READING AND FIX (same boot):** moss_vae_decode at the 7,733 shape: 831 conflicts + 27 unplanned, first
`site 365 aten::empty +512 meets site 364 aten::empty +512, placed 1 before; at vae_tile_groups 0/3->0 row_stats
0/16->0 body 67` -- group_stats' strip loop, the holder the LATEST placement (another site's): a kernel's workspace
by rule 9h''' -- but the rule put a size back once per latest placement ("one workspace of a size per op"), and
ATen's global reduction allocates TWO back to back (Reduce.cuh launch_reduce_kernel, libtorch 2.13 lines 1262-1263
and 1372-1373: buffer = allocate(global_memory_size()); semaphores = allocate(semaphore_size())), both 512 bytes
aligned for a small reduction (B x G fp64 outputs; sizeof(int) x grid.x semaphores), and an accumulation buffer
besides where the output cannot accumulate: the second 512 was called a conflict and the walk cascaded. FIX
(96b3a9f9, cuda_arena.cpp StageRegion::kOpWorkspaces = 3): a size is put back up to three times per latest
placement (the op's own workspaces, counted), a fourth is a kept instance's: a conflict.
AUDIT (96b3a9f9, sonnet): no defect. MEDIUM (3 proven for Reduce.cuh only -- its accumulation buffer,
Reduce.cuh:991, then buffer and semaphores): ACCEPTED, a kernel making more same-size workspaces shows as conflicts
in the readings, never silently. LOW (the count spans ops while the latest placement stays latest): ACCEPTED, it
resets at every placement; at most three events a placement are counted unplanned. NITs (two stale "once per size"
comments): FIXED ac6780e6.
**(c5d) READING 2 (12-21 08:46-08:52, 96b3a9f9):** moss_vae_decode 7,733 shape, 4 runs: conflicts 831 (unchanged),
unplanned 75 (was 27): the put-backs happen, the conflicts are not workspaces. The program (plan_eval_bench, body 67 =
row_stats pass 0, group_stats' first strip): `alloc 360 .. 363; alloc 364; free 364; alloc 365; free 365` -- 364
is `deviation.sum(...)`'s result, 365 `deviation.square_().sum(...)`'s, each a temporary freed at its statement's
end; the run holds its 364-matched allocation while 365 is placed. Not settled by reading (which run allocation
took 364's slot, or an unmatch refused): capture 3 running (plan_trace_dir one boot, logs/plan_traces_c5d, m-lines).
**(c5d) READING 3 -- CAUSE FOUND AND FIXED (12-21 08:55-08:57, capture 3, 35702568's run trace, m-lines):**
`a75497472 mp 360` (the fp64 strip), `a512 mp 361` (shift = mean: the output), `a4096` (no match) and `a512 mp 362`
-- the MEAN'S OWN global-reduction staging, buffer (4,096) and semaphores (512), which the trace never made; the
semaphores' range was free, so the cursor placed them on the next planned 512 bytes, `sum`'s zeros (362): every
512 after slid one (`mp 363` the run's sum, `mp 364` its squares -- held for the loop -- then the first
`deviation.sum(...)` met it: `mu 365` x3, `mc 365`). The workspace rule (9h''') catches a workspace only when its
matched range meets the latest placement; one that lands on a free planned range is invisible to any run-side
rule. The plan must make it. The plan system had the mechanism: the stock sum/mean/vector_norm Meta kernels
(reduction_plan.cu install_meta_reduction_planning) replay the installed CUDA reduction's staging inside a
"reduction" operator use -- but only under an opt-in StockReductionMirror, made for training steps (4ba067a0: the
autograd engine sums with the stock operator) on the premise that inference calls reduce_tensor; it does not (68
stock reductions outside training: group_stats, s3_dit, zimage, unet, regional, cosmos ...). FIX (one rule, the
trace's): the mirror is unconditional in every planning trace (MetaOperatorPlanningScope); StockReductionMirror and
its six scopes (train_stages x5, h3_vdn) deleted; reduce_tensor's Meta path makes no stock call, so nothing is
declared twice. sum() / mean() without dims decompose to the dim overloads (CompositeExplicitAutograd), covered.
NOT covered (other reduction kernels with global staging, if any: amax/max/var/std/argmax): a reading names them.
AUDIT (1eb676fd, sonnet): no double counting (reduce_tensor's Meta path, simulated_reduction, the native norm Metas
make no stock call). MEDIUM, CONFIRMED LIVE within minutes (glucose 09:12, h3_dit_sample 512x608, outcome=trace,
1.56 s: "no variant applies: variant 1: operator reduction makes 0 workspaces at this geometry, 2 at the trace"):
the reduction use's workspace list changed length with the geometry (none within a block, buffer + semaphores for a
global reduce), and a template's uses must keep their lists' length -- the mirror spread that to ~68 more sites.
FIXED by E30's convention (a zero-byte workspace keeps its place): walk_storage always makes the sub-iterator's two
workspaces, 0 bytes where the reduction stays in a block (Reduce.cuh: global_memory_size and semaphore_size are 0
then); the run allocates nothing for them, the cursor skips zero-byte sites. Left variable: a 64-bit-indexed
iterator's sub-iterator count (above 2^31 elements). LOW F2 (the stock replay did not raise
library_workspace_bytes to the kernel's peak, as reduce_tensor does): FIXED. LOW F3/F4 (no stock reduction runs in
descriptor code under a live scope today; Meta traces without a planning scope stay output-only, as before):
ACCEPTED, noted. NITs (dead reduction_plan.hpp includes in h3_vdn/train_stages, the header's "Once", the TODO's stale
name): FIXED.
**P3 READING 12-21 09:13 local (glucose on 1eb676fd since 09:07, the fifteenth boot today).** settle_checks 251,
differences 0, refusals 0, errors 0. Discards 0 on this boot and in every boot log today; 0 `[plan]` warning or
error lines. One info line, the trace above: a defect (a template that should have answered), fixed in the next
build. No item closed: the settling window starts when glucose stays on one build.
**(c5c) OPEN:** ltx_image_encode, 43 conflicts in one run (cat meets empty_strided): read when it recurs.
**P3 READING 12-21 10:2x local (glucose on 5cc9b613 since 09:18, the sixteenth boot today).** settle_checks 9,585,
differences 0, refusals 0, errors 0. Discards 0 on every op since 12-20 06:29Z; 0 `[plan]` warning or error lines.
Template share since boot: moss_dit_sample 98%, moss_text_encode 92%, moss_init_latent 88%, moss_vae_decode 79%,
anima_dit_sample 90%, sdxl vae_decode 47%, vae_encode 43%, denoise_base 52%, denoise_hires 24%, text_encode 0%
(58 "no variant yet"), ltx_vae_decode 0% (80 "no variant yet"). The per-hour trace rates are one hour of a fresh boot
(counters restart with the daemon), so they cannot show settling yet. No item closed: items 3, 4, 5, 8, 9, 11, 12 wait
for a boot that stays up long enough for their trace rates to fall.
**DEPLOY 12-23 09:37:20 local: glucose on 148092aa (E39's memo naming, 0129dd9e; E37's pending-free diagnostic,
94701b83 through 148092aa, five audits, every finding fixed; 76804063 after it changes comments only). Built exit 0,
plan_rules_check --only store PASSED; answering 09:37:33, plan store build id 15015e948062d5dd (the old build's
removed: the store starts cold, so items 5 and 9 read again from this boot), 0 error lines. THE HOLD FOR E40 ENDED:
E37's overdrafts recurred on cuda0 (four in 13 minutes) and only this diagnostic can read them; E40's self-arming
trace is in this build too. From now, P3 reads `[stage-plan] answer=memo<word` (E39) and execution-fit's
pending_free_peak_mib beside the slack (E37).**
**P3 READING 12-23 10:2x (148092aa, 1.5 h since 09:37, the store cold).** GET /plan: settle_checks 6,382,
differences 0, refusals 0, errors 0. 0 discards on every op, 0 undeclared, 0 overdrawn (664 regions served), 0
plan-proof, 0 [plan] warnings or errors, 0 [error] lines. E38: run_verify_answers 80, run_verified 45, misses 0,
unsettled 0. E39: `[execution-overdraft] kind=` 0; the [stage-plan] answer field now names each memo's origin:
memo<trace 620, memo<template+check 251, memo<template+verify 228, memo<template 187, memo<template+run-verify 45,
none (built outside plan_stage) 352, memo<unnamed 0 (every remember site stamped). E37: 789 execution-fit lines,
workspace slack at most 37.4 MiB, no overdraft; pending_free_peak_mib over 100 MiB on 618 of them, up to 8,982.8
MiB -- frees awaiting their events are the card's ordinary state (a weight eviction's bytes among them) and made
neither slack nor overdraft: the pending bytes alone do not explain 09:07-09:20, read at the next overdraft with
its span layout. Keys (disk store, the method since 09:2x): 1,255 in all, moss_dit_sample 49, moss_text_encode
32. R3 / full / runs per hour (h-1, h0; the store refilling): moss_dit_sample 12/24/120 (10.0%), 34/55/247
(13.8%); moss_text_encode 11.8%, 9.6%; moss_vae_decode 0.4%, 2.8%; vae_decode 4.2%, 1.9%; rrdb 4.9%, 2.1%;
denoise_base 3.3%, 0.6%. Template answer share: moss_dit_sample 98%, moss_text_encode 52%, moss_vae_decode 55%,
vae_decode 56%, denoise_base 51%, rrdb 51%. Items 5 and 9 OPEN (a cold store: read again as it fills).
**P3 READING 12-23 13:2x (148092aa, 3.8 h since 09:37).** GET /plan: settle_checks 15,247, differences 0,
refusals 0, errors 0. 0 discards on every op; 0 undeclared; 1,661 regions served, ONE OVERDRAWN (E41, above: job
35773797's sdxl_vae_encode on the 5080, 2.6 MiB over, its variant revoked -- the one `[plan-proof]` line, the one
`[plan]` warning, the one `[execution-overdraft] kind=` line); 0 [error] lines. E38: run_verify_answers 202,
run_verified 126, misses 0, unsettled 0. E39 answer field: memo<trace 970, memo<template+check 806, none 756,
memo<template 698, memo<template+verify 409, memo<template+run-verify 126. E37: 3,829 execution-fit lines, workspace
slack at most 40.8 MiB; the one overdraft was not slack (E41) -- the 09:07-09:20 cause still awaits its own
overdraft. Keys (disk store): 1,652 in all, moss_dit_sample 89, moss_text_encode 56. R3 / full / runs per hour
(h-2, h-1, h0): moss_dit_sample 13.8%, 13.7%, 6.8% (52/77/765); moss_text_encode 9.6%, 6.0%, 3.1%; moss_vae_decode
2.8%, 1.2%, 0.1%; moss_init_latent 2.2%, 0.5%, 0.1%; vae_decode 1.9%, 0.6%, 0.7%; denoise_base 0.6%, 0.1%, 0.8%;
rrdb 2.1%, 1.5%, 0.6% -- falling as the store fills. Template answer share: moss_dit_sample 98%, moss_text_encode
69%, moss_vae_decode 58%, vae_decode 61%, denoise_base 55%, rrdb 53%. Items 5 and 9 OPEN (R3 still 6.8% and 3.1%
an hour; read again). E41 found and fixed (61b72b5a), building, audit running.
**DEPLOY 12-23 13:30:32 local: glucose on ef182a4e (E41 after three audits: 61b72b5a, 7b2ffef7, ef182a4e; the
comments-only 6e776651 after it), answering 13:30:45, 0 error lines; plan store build id 0e38f3f8d1c5b531 (cold:
items 5 and 9 read again from this boot). E41 closes when the store's served runs show 0 overdrawn on the prepared-
input ops (sdxl vae_encode img2img, MOSS / Anima / H3 encodes) through a warm store.**
**P3 READING 12-23 14:2x (ef182a4e, 0.9 h since 13:30, the store cold).** GET /plan: settle_checks 8,407,
differences 0, refusals 0, errors 0. 0 discards on every op, 0 undeclared, 928 regions served, 0 overdrawn, 0
plan-proof, 0 [plan] warnings or errors, 0 [error] lines, 0 overdrafts. E38: run_verify_answers 124, run_verified 80,
misses 0, unsettled 0. E39 answer field: memo<trace 748, none 501, memo<template+check 454, memo<template 433,
memo<template+verify 230, memo<template+run-verify 79, book 1 (a plan worker's book answer, plan_cache's own word,
named). E41 READ ON PROD: the sdxl vae_encode region that overdrew at 12:47 (663.97 MiB) now declares kept 42.6 MiB
(22.4 + the 20.2 MiB prepared picture) and its runs keep exactly that, input class 0; the 4,341 MiB region of the
same op declares and keeps 42.2 MiB (21.9 + 20.2), served 4 times, 0 overdrawn -- the prepared picture is in the
kept term, judged and funded; every input-class peak left is a stage input's (gemma4_vision, LTX, MOSS DiT / VAE),
0 overdrawn. E37: 2,480 execution-fit lines, workspace slack at most 49.2 MiB. Keys (disk store): 1,380, moss_dit_sample
50, moss_text_encode 38. R3 / full / runs per hour (h-1, h0): moss_dit_sample 6.1%, 5.1% (37/56/719); moss_text_encode
6.5%, 2.8%; moss_vae_decode 0.8%, 0.7%; vae_decode 10.2%, 1.1%; vae_encode 11.2%, 0.7%; rrdb 11.8%, 0.5%;
denoise_base 0.0%, 0.4%. Template answer share: moss_dit_sample 98%, moss_text_encode 68%, moss_vae_decode 55%,
vae_decode 58%, vae_encode 57%, rrdb 57%, denoise_base 50%. Items 5 and 9 OPEN (a cold store again; read as it fills).
**P3 READING 12-23 16:2x (ef182a4e, 3.5 h since 13:30).** GET /plan: settle_checks 15,472, differences 0, refusals
0, errors 0. 0 discards on every op (31 ops), 0 undeclared, 2,509 regions served, 0 overdrawn, 0 plan-proof, 0
[plan] warnings or errors, 0 [error] lines, 0 overdrafts. E38: run_verify_answers 271, run_verified 168, misses 0,
unsettled 0. E39 answer field: memo<trace 1,384, memo<template+check 1,336, memo<template 1,217, none 1,159,
memo<template+verify 412, memo<template+run-verify 167, book 3. E41: sdxl vae_encode 279 offsets runs, 125 served,
0 overdrawn (input peak 0.0 on all; the prepared picture rides in declared kept). E37: 5,761 execution-fit lines,
granule slack at most 70.5 MiB, 0 overdrafts. Keys (disk store): 2,029; moss_dit_sample 79 (50 at 14:2x),
moss_text_encode 44 (38). R3 / full / runs per hour (h-2, h-1, h0 partial): moss_dit_sample 5.3%, 4.8%, 7.4%;
moss_text_encode 2.9%, 3.7%, 2.5%; moss_vae_decode 0.7%, 0.2%, 0.7%; vae_decode 1.1%, 0.4%, 0.5%; vae_encode 0.7%,
0.5%, 0.7%; rrdb 0.6%, 0.1%, 0.6%. Template answer share: moss_dit_sample 98%, moss_text_encode 76%, moss_vae_decode
59%, vae_decode 62%, vae_encode 59%, rrdb 60%. Items 5 and 9 OPEN: their keys still grow (moss_dit_sample +29 in
two hours), so R3 traces are new shapes, not repeats; read again as the key growth flattens.
**P3 READING 12-23 19:2x (ef182a4e, 5.5 h since 13:30).** GET /plan: settle_checks 24,186, differences 0, refusals
0, errors 0. 0 discards, 0 undeclared, 3,215 regions served, ONE overdrawn: h3_text_encode 18:35, 5.09 MB past its
plan with every class within its term -- E42 (found, proven by a run trace, fixed below). 0 [error] lines. E38:
run_verify_answers 399, run_verified 233, misses 0. E39: memo<trace 1,742, memo<template 1,722, memo<template+check
1,699, none 1,431, memo<template+verify 624, memo<template+run-verify 232, book 3. E41: sdxl vae_encode 152 served,
0 overdrawn. E37: 7,597 execution-fit lines, granule slack at most 70.5 MiB, the one overdraft E42's. Keys: 2,452;
moss_dit_sample 123, moss_text_encode 74. R3 / full / runs per hour (h-2..h0): moss_dit_sample 7.7%, 7.8%, 7.9%;
moss_text_encode 2.5%, 4.0%, 1.7%; moss_vae_decode 0.7%, 0.6%, 0.0%; vae_decode 0.6%, 0.5%, 1.2%; vae_encode 0.8%,
0.3%, 1.4%; rrdb 0.7%, 2.4%, 1.5%. Template share: moss_dit_sample 98%, moss_text_encode 75%. Items 5 and 9 OPEN
(keys still growing: moss_dit_sample +44 in three hours).
**DEPLOY 12-22 23:24:25 local: glucose on c3935a71 (E37's widened diagnostics after three audits: b919ff7f,
6f98e7a8, dd9e8823, c3935a71). Boot clean: answering 23:24:38, 0 error lines. A refusal the granule floor decided
(execution_held_locked_ with floor=false would have admitted it) and every claim's first overdraft on a band whose
granules outrun its bytes by more than a granule now name the slack's holders. The store is cold again.**
**P3 READING 12-22 23:13 local (glucose on 389bbbe1 since 21:52, 1.3 h, cold).** settle_checks 5,825,
differences 0, refusals 0, errors 0; 0 discards; 0 `[plan]` warning / error lines; 9f(B): 243 served, 0 overdrawn,
0 undeclared. E38 WORKS ON PROD TRAFFIC: run_verify_answers 88, run_verified 51, run_verify_misses 0,
run_verify_unsettled 0 (the rest awaiting their runs). R3 per run, the first hour from cold: moss_dit_sample 49 in 829
runs (5.9%; the cold hours before E38 read 8.0-14.3%), moss_text_encode 49 in 943 (5.2%; before 13.2-15.5%),
moss_vae_decode 23 in 9,346 (0.25%), moss_init_latent 3 in 866; template+run-verify answers: moss_text_encode 45,
moss_dit_sample 29, moss_vae_decode 9. Items 5 and 9 read at the next readings, as the store warms. E37 AGAIN: job
35757146 (ltx_dit_sample, the 5080, 23:11:05) failed plan_overdraft, this time "past its plan": planned workspace
1,116 MiB, peak 1,832 MiB (716 MiB over across 1,413 allocations) with granule_slack_peak_mib 2,391.1 -- the card's
workspace granules 4,389 MiB for 1,882 MiB of spans. Per op this boot (execution-fit): every other stage's slack
peak 1.4-30 MiB, the two other LTX DiT stages 1.9-2.0 MiB: the slack is made by THIS run, not by the op's normal
path. Both failures are LTX DiT on the 5080 (a 13 GB model on a 16 GB card). The holders were not named (only the
edge-granule cause was marked): b919ff7f names them whenever a band's granule floor decided a refusal, and at every
claim's first overdraft. Building; deployed next.
**DEPLOY 12-22 21:52:48 local: glucose on 389bbbe1 (E37's diagnostics, E38 after four audits, fcc655bf). THE HOLD
ENDED (E37, a defect). Boot clean: answering 21:53:01, 0 error lines, both cards' card-constants made. The store is
cold (a new build id): items 5 and 9 are read from here on E38's counters (GET /plan run_verify_answers / run_verified
/ run_verify_misses / run_verify_unsettled) and the MOSS ops' R3 traces per hour; E37 on execution-fit's
granule_slack_peak_mib per op.**
**P3 READING 12-22 21:13 local (glucose HELD on d19f49de since 16:19, 4.9 h).** settle_checks 29,447, differences
0, refusals 0, errors 0; 0 discards on every op; 0 `template discarded`, 0 `[plan]` warning / error lines; 9f(B):
2,230 served runs, 0 overdrawn, 0 undeclared, 0 revocations (E35 holds: closes once its fix is on the next boot's
first hours too, as E37's deploy restarts the store). ONE JOB FAILURE: plan_overdraft on the 5080 at 20:30 (job
35754000, ltx_dit_sample inside its plan, refused on granule slack): E37 above, a defect, so THE HOLD ENDS with its
diagnostics' deploy. R3 per run (h-3, h-2, h-1): vae_decode 1.9%, 0.7%, 0.4%; rrdb 1.6%, 0.8%, 0; denoise_base
0.4-0.9%; moss_vae_decode 0.9%, 0.5%, 1.0% (item 3 stays closed); moss_init_latent 0.1-3.7%; moss_dit_sample 11.5%,
12.5%, 11.8%; moss_text_encode 11.3%, 8.8%, 7.9%. Items 5 and 9 OPEN, and the 19:13 reading's cause is CORRECTED:
the traces recur on existing keys as the range rule meets record values (E38): waiting cannot close them; E38's
run verification is the forward step.
**P3 READING 12-22 19:13 local (glucose HELD on d19f49de since 16:19, 2.9 h).** settle_checks 17,852, differences
0, refusals 0, errors 0; 0 discards on every op; 0 `template discarded`, 0 `[plan]` warning / error lines; 9f(B):
1,469 served runs, 0 overdrawn, 0 undeclared on every op, 0 `[plan-proof]` revocations. The boot's one `[error]`
line (18:27:35, `[execution-plan]` dev=1 REFUSED a 45 MiB fb-ring for ltx_text_encode, 4 MiB past the 5080's
budget at its edge granules) is the ring-rescue path: the ring was served 14.3 ms later and job 35751135 finished;
not a plan defect. R3 / full / runs per hour (h-3, h-2, h-1): vae_decode 2.9%, 1.2%, 1.8%; vae_encode 1.7%, 0.7%,
1.4%; rrdb 2.3%, 1.5%, 1.6%; denoise_base 2.9%, 0.4%, 0.4%; denoise_hires 5.6%, 1.5%, 0.5%; text_encode 0;
moss_init_latent 0.7%, 0.6%, 0.1%; moss_hires_encode 0; moss_vae_decode 31/77/1,052, 33/138/3,887, 56/201/6,904
(2.9%, 0.8%, 0.8%): ITEM 3 CLOSED. MOSS DiT and text NOT SETTLED: moss_dit_sample 8.8%, 14.3%, 10.8% (81 R3 in 752
runs the last hour), moss_text_encode 13.2%, 14.3%, 10.8%. Cause read, not a defect: their R3 is about two traces
per NEW KEY (moss_text_encode 90 keys, 87 "a division entry" + 93 "a symbol's range", the range being
moss.prompt.0.tokens widening; moss_dit_sample 137 keys, 162 R3), and keys still arrive with traffic (dit +43, +39,
+55 an hour; text +30, +24, +36), unlike moss_vae_decode's (+80, +36, +14). So their per-run R3 tracks the new-key
rate and falls when the key mix saturates, as on the 75495ecd boot (7.6% -> 2.7% by hour 9). Items 5 and 9 stay
open; E35's undeclared count stays 0 over the held boot (read again at the next reading, then closed). THE HOLD
STAYS: a restart empties the store (build id) and restarts items 5 and 9 from cold; fcc655bf waits for the hold's
end.
**P3 READING 12-22 17:13 local (glucose HELD on d19f49de since 16:19, 0.9 h, cold start).** settle_checks 3,393,
differences 0, refusals 0, errors 0; 0 discards, 0 `[plan]` warning / error lines, 0 errors; 9f(B): 493 served
runs, 0 overdrawn, 0 undeclared on every op (E35 holding), 0 revocations. First hour from an empty store (each
key's first trace): untraced 68-99.8% per op; R3 per run vae_decode 2.9% (48,620 runs), vae_encode 1.6%, rrdb 2.2%,
denoise_base 2.7%, text_encode 0; MOSS moss_vae_decode 2.6% (1,420), moss_init_latent 0.6%, moss_hires_encode 0,
moss_dit_sample 8.0% (137), moss_text_encode 15.5% (142); H3 / LTX ops 0-14% on 12-70 runs. No item closed: the
first hour of a cold store cannot show settling; read hourly from here.
**P3 READING 12-22 15:2x local (glucose: NINE boots since 13:16 -- E32 + 9f(B), then E33 / E34 / E35's fixes, each
a fresh build id and so an EMPTY plan store: every boot started cold).** Discards 0, `[plan]` warning / error lines
0 and error lines 0 in every one of the nine boot logs (19:16Z-21:19Z); settle_checks summed over the five boots the
10-minute snapshots caught: 1,816, differences 0, refusals 0, errors 0. Per op over those boots (cold starts, so
traces are each key's first): untraced share 71-99.8%; R3 per run vae_decode 2.8% (42,621 runs), vae_encode 2.3%,
rrdb 2.5%, denoise_base 2.3%, tagger 0.1%, text_encode 0 (no variant yet: by design); MOSS -- the E32 deploy --
moss_vae_decode 1.4% R3 per run over 806 runs FROM COLD against 3.5-4.3% on the warm held boot (the over-keying's
range records gone: E32's first evidence), moss_dit_sample 10.5% and moss_text_encode 9.9% over 76-81 runs (too
few cold runs to read). No item closed: items 3, 5, 9 need one boot held long enough on the final build to read
settled rates. PLAN: hold glucose on the build that closes E35 (the moss_text_encode 0.25 MiB allocation, its
callers on the run line since 8e4e0c77), then read hourly as on the 12-22 held boot.
**P3 READING 12-22 13:1x local (glucose on 75495ecd since 01:51, 11.2 h, the held boot; THE HOLD ENDS).**
settle_checks 49,897, differences 0, refusals 0, errors 0; 0 discards on every op; 0 `template discarded` / 0
`[plan]` warning or error lines this boot. R3 / full traces / runs in the last three hours (h-3, h-2, h-1):
vae_decode 436/1,610/80,324, 130/399/18,794, 48/356/20,263 (0.5%, 0.7%, 0.2%); vae_encode 0.1-0.4%; rrdb 0.6-2.1%;
denoise_base 0.4-0.6%; denoise_hires 0-0.8%; text_encode 0 R3 (its "no variant yet", settled as designed); H3 and LTX
ops 0-4 R3 an hour. MOSS IS FLAT, the 11:13 fall was a quiet hour, not settling: moss_vae_decode 4.2%, 3.5%, 4.3%
(338 R3 in 7,840 runs the last hour, the busiest); moss_dit_sample 5.5%, 5.3%, 3.9%; moss_text_encode 4.0%, 4.5%,
4.9%; moss_init_latent 4.1%, 5.5%, 3.5%; moss_hires_encode 0%, 7.4%, 15.6%: R3 grows with MOSS traffic (362 -> 945
dit runs an hour), the E32 signature (every new LoRA / step / cfg mix is a new key whose unread symbols record ranges).
No item closed; items 3, 5, 9 cannot settle on this build. DECISION: the held boot has proven what it can (items 4, 8,
11, 12 closed on it, 0 discards and 0 settle differences over 11 h); waiting longer reads the same over-keying. The
hold ends: E32 + 9f(B) steps 1-5 deploy on glucose now, and items 3, 5, 9 are read on that boot (E32's deploy checks
and 9f(B)'s served / overdrawn / undeclared counts and `[plan-proof]` revocations with them).
**P3 READING 12-22 11:13 local (glucose on 75495ecd since 01:51, 9.4 h, the held boot).** settle_checks 40,734,
differences 0, refusals 0, errors 0; 0 discards on every op; 0 `template discarded` / 0 `[plan]` warning or error
lines this boot. R3 traces / runs in the last three full hours (13:52-16:52Z): vae_decode 172/40,439,
423/70,982, 120/27,307 (0.4-0.6%); vae_encode 58/9,165, 84/21,501, 6/8,037 (to 0.07%); rrdb 48/4,443, 34/10,946,
56/5,319 (0.3-1%); denoise_base 7/919, 9/1,566, 6/550 (0.6-1.1%); denoise_hires 5/243, 0/532, 3/260; MOSS FALLING
at last: moss_dit_sample 31/409, 20/182, 6/220 (7.6% -> 2.7%), moss_text_encode 7.5% -> 1.9%, moss_init_latent
4.9% -> 1.1%, moss_vae_decode 6.3% -> 2.3%, moss_hires_encode 0; H3 ops 0-1 an hour; LTX ops 0 or one busy hour
(ltx_vae_decode 40/1,280). CLOSED: item 4 (video lengths) and item 8 (h3_audio_decode, ltx_vae_decode). OPEN: item
3 (moss_vae_decode 2.3%, falling; E32 changes its keys at the deploy), items 5 and 9 (moss_dit_sample's first falling
hour: confirm at the next reading). P3 stays open with items 3, 5, 9.
**P3 READING 12-22 09:13 local (glucose on 75495ecd since 01:51, 7.4 h, the held boot).** settle_checks 31,359,
differences 0, refusals 0, errors 0; 0 `template discarded` / 0 `[plan]` warning or error lines this boot. The
snapshot record since 12-20 holds two discards, both before this boot and both fixed: ltx_dit_sample "variant
limit" x2 at 12-20 13:08 (E30, 06374347) and moss_text_encode "no template" at 12-22 01:40 (aten::kron, 19e1bc64,
the boot before this one). Untraced share of runs (memo + template): 74-100% per op. R3 traces per hour (h1..h8)
and % of runs: vae_decode 231, 354, 39, 202, 135, 324, 189, 122 (0.4-4.2%, its keys saturated: 0-8 new/h since h3:
the per-key range records' log tail, traffic-driven); rrdb 48 .. 26 (0.4-8%); denoise_base 10, 4, 1, 0, 1, 4, 10, 4
(0-2.2%); denoise_hires 0-11; H3 ops 0-5 each; LTX ops 0-8 each (ltx_vae_decode's 82 "other" in h6: new lengths'
first traces); MOSS: moss_dit_sample 7-18% of runs, moss_text_encode 6-18%, moss_init_latent 6-15%,
moss_vae_decode 4-15%, moss_hires_encode 3-21% -- not falling (E32: built, not deployed). CLOSED: item 11
(h3_vae_decode) and item 12 (denoise_base). OPEN: item 3 (moss_vae_decode: E32's deploy), items 5 and 9
(moss_dit_sample: its R3 is READ symbols -- division entries, latent_h, prompt tokens -- on keys still arriving
(7-32/h); read again after E32's deploy changes the MOSS key mix), items 4 and 8 (the video ops: 0-8 R3/h, too few
runs an hour to read a fall; read over a full day of this boot).
**P3 READING 12-22 07:13 local (glucose on 75495ecd since 01:51, 5.4 h, the held boot).** settle_checks 22,050,
differences 0, refusals 0, errors 0; 0 discards on every op; 0 `template discarded` / 0 `[plan]` warning or error
lines. MEASURE CORRECTED: the template share counted answered/(answered+traces) and left out memo answers; counted
over every job outcome (memo, template, template+check, trace), every op answers >= 90% of its runs without a trace
(text_encode 92 traces in 1,262 runs: 88 "no variant yet" over 72 keys -- one trace per new key, both cards' flights
apart, the exact-by-design op of 12-17: SETTLED as designed). R3 traces per run by boot hour: rrdb 7% -> 0.9%,
vae_decode 2.3% -> 1.3%, vae_encode 3.2% -> 1.3%, denoise_base 3% -> 0.4%, denoise_hires 17% -> 0: falling. FLAT:
moss_vae_decode 11% (238/2113 .. 488/4345), moss_text_encode / moss_init_latent / moss_dit_sample 7-15%,
moss_hires_encode 17%. New keys per hour: vae_decode 294, 141, 0, 6, 0 and rrdb 52 .. 0 (saturated), against
moss_vae_decode 166, 84, 84, 134, 138 and moss_hires_encode 40, 0, 22, 73, 77 (never saturating). The log's R3
reasons this boot: moss_vae_decode "symbol moss.prompt.0.tokens (unread) outside its verified range" 953, .1.tokens
380; moss_hires_encode moss.latent_h (unread) 506, prompt.0.tokens (unread) 194; moss_text_encode moss.latent_h
(unread) 199: unread symbols' range records on keys that keep arriving. Cause found: E32 below. No item closed.
- [x] **E33** (CLOSED 12-24 16:3x: serve_proven decides serving on prod -- 1,095-2,246 served regions a reading, no serving defect of its kind) (FOUND 12-22 13:2x by the deploy of E32 + 9f(B) on glucose; FIXED f4372ec5) **9f(B)'s serve_proven
  DEADLOCKED the boot.** The daemon stopped at 13:16:41 after JTP-3's parameters, before HTTP: the main thread in
  SchedulerDriver::seat_taggers waited on the tagger's async seat sizing, whose stack was tagger_seat_budget ->
  shared_model_plans -> plan_stage -> plan_stage_counted -> finished (plan_cache.cpp:2357) -> serve_proven ->
  `std::lock_guard lock(entry->mu)` (1129). finished() runs at two sites (the verified-trace return, 2357, and the
  served-template return, 2117) INSIDE the key's entry lock, and serve_proven took that non-recursive lock again to
  read the variant's proof: a self-deadlock on the first trace of any key. Five audits read serve_proven's own body
  and its after-finish ordering, none its callers' lock scope. FIX: serve_proven moves to plan_stage, after
  plan_stage_counted returns (no plan-cache lock is held there; every answer, unbuilt's and memo hits' too, leaves
  through it, after request.finish, so the decision's ordering is unchanged). Audited for every other lock re-entry or
  inversion the 9f(B) commits added (arena locks into store / note_variant_run, VmmSpace overdraft reads). Glucose was
  down 13:16-13:27 (the hung daemon ignored SIGTERM; killed by its exact pid; the bot's worker 43 retried; the other
  burrows served); the fixed build answered 10 s after its start. LESSON for every audit brief: a function that takes
  a lock is audited at each of its callers' lock scopes.
  AUDIT of f4372ec5: no lock re-entry or inversion left in the 9f(B) commits (arena -> run_records / kept leaf locks;
  note_variant_run only after the arena lock; proof lock released before entry->mu; VmmSpace a leaf). Two LOWs, fixed
  in 50de0af0: (1) a region held past its end and released by a FREE (release_if_done_locked_, record_use's stream
  conflict) queued its report until the next stage's close or retirement -- a defective served run could reach its
  proof late, or never, leaving its variant served (fail open). FIX: Arena::ReportingLock, the one lock of every path
  that may end a region (allocate, deallocate, record_use, close_stage_offsets, retire_execution_pool_; the last two's
  hand-written swap-and-log removed): reports queued under it are said by it after the unlock. (2) a probe's
  unremembered recursion decides serving twice (its own plan_stage and the outer one): idempotent (a served plan is
  skipped, a shadow one decided again from the same proof), stated. NIT not adopted: a thread_local "entry lock held"
  assert in finished() -- serve_proven no longer runs there, and the assert would guard a call that no longer exists.
- [x] **E34** (CLOSED 12-24 16:3x: undeclared on 5 of 12,346 runs over the day, each E49's class (a kept or run-only carve past its term), not E34's every-run undeclared) (FOUND 12-22 13:3x, glucose's first boot of 9f(B), f4372ec5) **Every run is UNDECLARED: 9f(B)
  serves nothing.** The first 10 kept runs (h3 x5, text_encode, denoise_base, vae_decode) all `undeclared=1`, so all
  defective, so no variant can ever reach the rule of three (fail safe: nothing is underfunded, nothing served). The
  kept class (program allocations the cursor matches as kept to the stage's end, filed beside the region) exceeds
  the declared `output_bytes` on every op: vae_decode 20.9 MiB, h3_vae_decode 827 MiB, h3_image_encode 0.7 MiB; and
  h3_text_encode's off-program peak 23.4 MiB passes its declared transient_load_bytes. The previous boot's log gives
  the scale over 11 h: kept_peak medians vae_decode 52 MiB, moss_dit_sample 240, h3_vae_decode 3,210, rrdb 69; the
  plan's own OffsetPlan::never_freed is 0 on every op (the to_end instances are not homes of the offset plan, so the
  plan has no figure of its own for them). STEP (1): the run line now says the terms it judged the run against
  (`declared_kept_mib`, `declared_off_program_mib`, 4c9be107) -- one boot's runs then say which term is short and by
  how much; STEP (2): read what the kept class holds against what output_bytes counts (an audit reads the code beside
  the measurement), then decide K from the code and the numbers: the declared term made right (admission funds it
  today -- a short output_bytes is an admission defect of its own), or the class narrowed to what the plan declares.
  With 4c9be107: queue_region_report_locked_ says a report queued outside a ReportingLock (the audit's LOW of
  50de0af0: the guard instead of the call-graph's luck), and a report whose line failed still feeds its proof.
  READ (4c9be107's boot, 13:38): kept vs declared output_bytes -- h3_vae_decode 826.9 / 399.7 MiB, h3_text_encode
  60.4 / 6.6, h3_dit_sample 18.4 / 4.1, h3_audio_decode 21.9 / 1.3, h3_image_encode 0.7 / 0.1: 2-17x. CAUSE (the
  audit of 4c9be107, read in the code): a site is `to_end` when its instance is freed at the root AFTER the program's
  last own op (plan_offsets.cpp `trailing_`, add_rule) -- the stage's outputs AND the last op's inputs and any tail
  temporary (a decode's last full-size feature map beside its RGB output; a list of chunks a final cat read, every
  chunk beside the cat). output_bytes is the returned outputs only. Also two unit faults: the arena filed the pool
  block's span bytes (a cached block's slack) against 512-aligned storage; an input site's instance allocated outside
  an Input scope was filed Kept. DECISION (98e205ac): the kept term is the OFFSETS' OWN figure, OffsetPlan::kept_to_end
  -- every to_end instance of a non-input site (a trailing free's, a never-freed one's), at its unit times its
  instances. EXACT, not a bound: each is made before the program's last own op (nothing is made after it) and freed
  after it, so all are alive at once there and the sum is their peak. It is the cursor's judged term and
  serve_proven's K (a served plan is funded region + residual + kept_to_end); StageOffsetsSource::declared_kept
  removed. The arena files each class at the allocation's aligned bytes (the instance the plan counts; a cached
  block's slack is the pool's, which the claim's overdraft reads -- `overdrawn`), and an unscoped input as Input
  (input_copy_bytes; `unscoped_inputs` still counted). Report faults (a report queued outside a ReportingLock, one
  lost to a failed queue) are counted under the lock and said after it by the next ReportingLock (no file work under
  the arena's lock; the audit's LOWs of 4c9be107). ALTERNATIVE REJECTED: narrowing Kept to the returned outputs -- it
  would hide the tail instances' real pool bytes from the proof, which a served plan must fund.
  PROVEN on glucose (98e205ac, 13:49): the first 15 runs -- text_encode, denoise_base, denoise_hires, vae_decode x3,
  rrdb, vae_encode, ltx_image_encode, ltx_text_encode, ltx_connect, ltx_dit_sample, ltx_vae_decode -- kept_peak_mib
  EQUALS declared_kept_mib on every one (5.4/5.4, 21.0/21.0, 84.0/84.0, 66.0/66.0, 212.7/212.7 ...), undeclared 0;
  denoise_base's off-program 56.2 MiB is within its declared 610 (E35 is narrower than its first reading). AUDIT of
  98e205ac: MEDIUM -- complete_rules added a never-freed home's whole range (never_freed and now kept_to_end) where
  free rules already covered part of it (first match wins at run): FIXED b33934d8, the uncovered remainder
  (total - covered). LOW -- filing the run-only class at the aligned ask dropped a cached block's slack from the
  residual, which is FUNDING: FIXED b33934d8, run-only at the block's held bytes, the declared classes (kept, input,
  off-program: judged against plan terms) at the ask. LOW (kept_to_end counts tail workspaces freed right after
  their op, an over-bound): the runs above show equality, no slack; watched as a drop in served stages. NIT (the
  unsaid-report count waits for the next ReportingLock): as designed, no file work under the arena's lock.
- [x] **E35** (CLOSED 12-24 16:2x: the day's 1,065 denoise_base runs and every other op declared their off-program work but one run, 12-23 22:18's, in E45's concurrent window; the 16:10 repro's nine loads, the cold stablemondaiSDG among them, carved exactly their declarations -- the declarations are complete, the one run a departure, E45's) (FOUND 12-22 13:38, the same run lines) **Off-program work past its declared transient_load_bytes.**
  h3_text_encode: off_program_peak 23.4 MiB in 1,050 off-program allocations every run, declared 0; denoise_base
  56.2 MiB (40 allocations) on the first boot. Off-program work is a ModelLoader load inside the stage (build, pour,
  finish: model_loader.hpp's StageAllocationScope) or the MOSS bake's merge; the plan must declare its transient
  (transient_load_bytes) -- H3's plan declares only the LoRA attach's (h3_resource_plan.cpp ~691), SDXL's the
  resident pack's expansion (sdxl_resource_plan.cpp ~612, 777). Each such op's runs stay undeclared (defective: never
  served -- safe, the shadow pool figure funds the run) until its plan declares the load. NEXT: one boot's run lines
  per op (measured vs declared off-program), then each family's load transient declared from its loader's own
  computation (no guessed sizes: the loader's plan, as LTX's weights.peak_bytes() - live_bytes()).
  READ (b33934d8's boot, 13:54-14:21, 9f(B)'s FIRST SERVED RUNS): 101 served runs -- vae_decode 42, rrdb 21,
  denoise_base 20, vae_encode 16, denoise_hires 2 -- with 0 overdrawn, 0 conflicts / unplanned / held / failed /
  lost / refused, 0 `[plan-proof]` revocations, 0 errors, 0 discards: the rule of three met within ~20 clean runs of
  a key on one boot, and every served run within region + residual + kept. Undeclared runs: MOSS only --
  moss_dit_sample x2 (the merge's pool: off_program 6,300 / 8,514 allocations, peak 82-83 MiB, declared 0; a merge
  region matches nothing, so it proves nothing, but the FUNDING is the defect) and moss_text_encode x2 (one
  off-program allocation, 0.2 MiB, declared 0, on the runs that loaded the encoder in the stage).
  THE MERGE (fe08aab4): the plan folded it into activation_bytes = max(activation, merge), which
  StageResourcePlan::workspace_bytes() never funds beside a pool figure (activation counts only when
  workspace_reuse_bytes is 0): the merge has always run on the pool figure's slack, and a SERVED moss_dit_sample
  (region + residual + kept) would run it unfunded. It is off-program work outside the traced program: now declared
  transient_load_bytes += the bake plan's merge working set (199-364 MiB per stack, against the 82 MiB measured
  peak -- the declaration bounds the run), beside the load's own transient (a constant of the key: moss_merge_bytes
  is keyed). THE TEXT LOAD's 0.2 MiB: the cold load builds the module, restores it into its weight slot
  (restore_module_into_slot = restore_module_from_host into one slot) and binds the embedding source; the pool
  block is outside the restore. Rather than guess it, an undeclared run now names the load whose work set its
  off-program peak (`off_program_by=[tenant]`, from fb::WeightTenantScope, fe08aab4); declared from the named
  load's own code at the next reading.
  AUDIT of fe08aab4 / 653f3fa6: no defect above MEDIUM. MEDIUM (an over-count, kept and stated): the merge is now
  SUMMED beside the pool (workspace_bytes adds transient_load_bytes) where its scratch retires before the first
  forward, so the true peak is the larger -- the same sum every family's load transient already pays; the phase
  model that would take the max is E36, for every family at once. LOWs fixed in 9c2fc196: off_program_by stores the
  tenant only (no string built under the arena's lock but the copy at a new peak; the merge inside the DiT's load is
  attributed to the DiT tenant, as it should be -- the comment said otherwise); the bake plan line prints its
  transient_load. NIT kept: the suffix prints exactly when the off-program term is past its declaration.
  READ (fe08aab4's boot, 14:27-14:37): moss_dit_sample 0 undeclared in 8 runs (the merge declared); moss_text_encode
  2 of 6 undeclared, 0.2 MiB, `off_program_by=[outside any load]` -- the restore's own tenant scope names the slot
  by weights.label(), empty for a prepared master: the block is the restore's conversion scratch. CAUSE, FLEET-WIDE:
  six families measured their load on Meta (restore_module_from_host in a MetaAllocationTraceScope -- its own
  simulation, never the program's sites) and kept ONLY its live bytes as resident weights, dropping the scratch past
  them: BiRefNet, the Gemma 4 vision tower, the text embedder, the LTX VAE, MOSS text and MOSS DiT; LTX's own
  measure_load and SDXL's fp8 expansion declared it. And H3 text loaded INSIDE its forward's trace scope ("load
  scratch and the forward in the same execution pool"), so its scratch became 1,126 program sites no run walks
  (h3_text_encode's skipped=1126) while the run's own scratch, off-program, went to the pool undeclared (23.4 MiB).
  FIX (7f4f5650): ONE primitive, measure_meta_load (meta_allocation_trace.hpp: a load in its own Meta simulation at
  the device alignment -> live, peak, allocated; transient() = peak - live), used by every family's load
  measurement, each declaring transient() as transient_load_bytes (LTX's measure_load now on it too). H3 text's load
  measured apart, its forward traced from an empty pool -- which is what the streamed alternatives traced a second
  time for: that duplicate trace and modes()'s streamed_workspace parameter removed. A family whose loads never run
  inside its stage now declares a scratch it does not pay: an over-bound, never under; E36 makes it the max with the
  program phase. Proof on glucose: moss_text_encode and h3_text_encode undeclared 0, h3_text_encode skipped 0.
  AUDIT of 7f4f5650 (CORRECTS the fix's claim): a plain restore (restore_module_from_host) makes NO scratch -- on
  Meta it binds empty_strided storage and copies in place, on CUDA it DMAs through the pinned staging ring into the
  bound tensor -- so for BiRefNet, the vision tower, the LTX VAE, MOSS text and DiT and the bf16 text embedder the
  measured transient is 0 by construction: the conversion unifies the measurement (one primitive) but declares
  nothing new there. Real load scratch is in H3 text (unswizzle, conversions), the int8 text embedder's transposed
  hold, LoRA attaches and the MOSS merge. So moss_text_encode's 0.2 MiB is NOT its restore: the 7f4f5650 boot
  confirmed it (undeclared, declared 0). The H3 VAE / audio / image-encode loads, still inside their traces: no
  defect -- their weights are paused out of the trace (allocate_h3_weight) and last night's 52-53 runs each show
  skipped 0, off_program 0. FIXES (9eb43e5f): measure_meta_load pauses the plan trace itself (H3 text measured
  without a pause, its load recorded as a non-capturing body); the H3 LoRA attach and the SDXL fp8 expansion -- the
  last hand-written copies -- on the primitive; its peak-minus-final-live semantics stated (exact where the scratch
  peaks with every kept tensor bound, an under-bound otherwise); off_program_by now gives the allocation's lifetime
  and size beside its tenant, to name the 0.2 MiB from the run itself. LOW kept: H3's streamed alternatives carry
  the resident load's transient (an over-bound: the streamed load packs the same non-layer weights).
  FOUND (8e4e0c77 / f88337cc, the run line's own callers, 15:50): moss_text_encode's 0.25 MiB is
  int8cr::hadamard_regular (int8_convrot.cu) -> transfer_prepared_tensor, called by dequantize_weight from
  Qwen35TextEncoderImpl::embed in stage_text_encode: the ConvRot rotation, a PROCESS constant cached per (size,
  card, dtype) forever, made by the first stage on each card that dequantised an embedding -- inside that stage
  (its OffProgram scope), so a block of that stage's execution pool held for the process, and the run undeclared
  (its variant's proof defective for good: never served). It is no stage's work and no plan should declare it.
  FIX (1c9524ce): each card's process constant made AT BOOT (main, after warm_pinned_models, before any stage) in a
  named weight slot of its own ("card-constants:int8cr-hadamard:cudaN": Lifetime::Weights, its tenant, an open
  fill of its aligned bytes -- the slot path every boot-time load takes), by int8cr::make_card_constants; every
  CUDA caller asks (kGroupSize, fp32); a CUDA key not made at boot throws (never made in a stage again); host and
  Meta keys made on first use as before. The audit (f88337cc's): ::backtrace primed at startup in every
  configuration (it was primed only with a trace dir, and the capture ran it under the arena's lock), the capture
  gated on a peak past the declared term, caller resolution in its own try. PROVEN on glucose (1c9524ce, 15:59):
  both cards' `[weight-fill] 'card-constants:int8cr-hadamard:cudaN' contiguous slot` at boot; moss_text_encode 8
  runs, off-program peak 0.0, undeclared 0; `undeclared=1` 0 on EVERY op of the boot; 0 errors, 0 discards.
  AUDIT of 1c9524ce: MEDIUM -- the slot's safety rested only on the fresh-fill guard (fresh_unpinned_, which no
  path clears for a row-less slot): any later change that clears it would make the slot reclaimable under the live
  cached tensor (the NaN class). FIXED 77c0e9b4: the slot is POLICY-pinned for the process -- the existing permanent
  state (a configured residency nothing releases): every reclaim, refill and eviction refuses a pinned slot, the
  admission ceiling counts it immovable (the NIT), and the orphaned-pin audit checks stage pins only.
  LOWs fixed there: a fill that did not open, a constant in no slot (pin_tenant 0) and a laned card with no carved
  arena are boot failures (no silent band placement, no card that would throw at its first embedding); the
  `card-constants:` tenant prefix (fb::kCardConstantTenantPrefix) exempt from the [vram-slots] ORPHAN? marker; no
  allocation in the caller resolution's catch handler. LOW kept: a 256 KiB slot costs its granule -- one per card,
  made first at boot, in the budget before the seal.
  READ (77c0e9b4's boot, 16:10-16:17): both cards' constants in their slots; 61 runs, undeclared 0, SERVED 49,
  overdrawn 0, 0 errors, 0 discards, 0 revocations, 0 ORPHAN markers. AUDIT of 77c0e9b4: MEDIUM -- [defaults]
  fb_arena_slots = false (a supported configuration: residency has its slots-off branch) would now fail the boot:
  FIXED d19f49de, there the constant is a durable band block (nothing evicts band blocks), said at info. LOWs fixed
  there: the slot proven to HOLD the constant (slot_inventory used > 0: begin_fill names the slot before any
  allocation, so the pin alone proved only the name) before its pin; a failure takes the carve failure's teardown
  (probes and CpuMeter stopped, exit 2) with a critical line, not a bare throw; the all_pinned comment (policy pins
  count); the prefix constant above the comment it had split. LOW kept: the ceiling loses the slot's granule (2 MiB
  a card), the honest cost of a permanent block.
  AUDIT of d19f49de: no defect above LOW; the exit at that point is safe (the lint exit's own: no stage, runner,
  listener or bus started; the reaper and monitors join by RAII). LOWs fixed in fcc655bf (built; deployed at the
  next allowed restart, the hold stands): the constant proven inside its slot by its storage's address (a bump
  proves only that something was placed); a non-standard exception takes the same teardown. NIT kept: the slots-off
  line's "durable band block" holds while weights are always arena-served (g_serve_weights has no reader).
  HOLD: glucose stays on d19f49de (16:19) for the P3 reading of items 3, 5, 9 and E35's close (undeclared 0 on every
  op over the held boot); no restart until that reading unless a defect is found.
- [x] **E36** (FOUND 12-22 14:3x, E35's audit) **Admission sums a stage's LOAD phase and its PROGRAM phase.**
  workspace_bytes() = input_copy + transient_load + pool + library: a stage's in-stage loads (ModelLoader's build /
  pour / finish, the MOSS merge) run BEFORE its program's first allocation and their scratch is freed into the same
  execution pool (the arena files it Off, then the program's blocks reuse the pool), so the stage's peak is
  max(load phase, program phase), not the sum. The plan's own pool figure is already a heap simulation's peak
  (max over time of the live sum: the XLA convention -- its compiler reports the program's peak and what is live
  at it, openxla.org/xprof/memory_viewer; HloLiveRange / GlobalDecreasingSizeBestFitHeap in memory space
  assignment); the load phase is the one term outside that timeline. Serving research: dLLM-Serve
  (arXiv 2512.17077, 2025) shows a phase-multiplexed scheduler admitting per phase recovers the headroom a
  black-box worst-phase reservation wastes -- the same over-reservation, inside one stage. DESIGN TO DECIDE (after
  E35's declarations are complete, so every load's term is real): the stage's figure as max(load terms, program
  terms) where the arena PROVES the phases disjoint (the Off class's live bytes 0 at the region's first program
  allocation -- measured per run like the kept class, a run where they overlap defective), the sum otherwise.
  Not before: a max over an undeclared load would underfund it.
  RE-READ 12-24 15:xx (the owner: finish the remaining design work): E36's premise is no longer the arena's. Since
  E42 (12-23) an Off block serves only Off asks of its own phase (StageRegion::block_serves), and a freed block stays
  CACHED in the stage's execution pool until the pool retires (the caching rule pool_block_serves simulates): the
  load phase's carve is held through the whole program, never reused by it -- so the stage's real peak IS
  load + program today, and the sum admission takes is exact. A max now would underfund every stage that loads.
  DECIDED DESIGN (to build): the saving needs the arena to give the load phase's bytes back at the phase boundary,
  then admission may take max(load, program). (1) At a region's first program allocation after an off phase
  (t_pool_class != Off, the region holding Off blocks of a phase no OffProgram scope still runs), the arena releases
  that phase's CACHED Off blocks from the pool (the ordinary pool-release path: stream-fenced like any freed
  block), so the program's carve draws from the same granules -- the XLA-style timeline the plan's pool figure
  already models, now with the load phase on it. (2) The proof: the Off class's LIVE bytes at that allocation must
  be 0 (every load temporary freed before the program starts); a run where a load's tensor is still live then
  keeps its block, is counted (a new run-defect counter, `off_live_at_program`), and its variant's figure stays the
  sum. (3) Admission: workspace_bytes() takes input_copy + max(transient_load, pool + library) for a stage whose
  variant has proven (2) on its runs (the 9f(B) serve_proven pattern: a proof per variant, revoked on a defect),
  the sum otherwise. Prerequisite unchanged: E35's declarations complete (the one undeclared off-program case of
  the day, stablemondaiSDG's 58 MiB at 12-23 22:18, is read first) -- a max over an undeclared load underfunds.
  Research basis: XLA memory-space assignment's live-range peak (openxla.org/xprof/memory_viewer, HloLiveRange) for
  (1); dLLM-Serve's phase-multiplexed admission (arXiv 2512.17077) for (3).
  STEP 1 BUILT (this commit; E35 closed 12-24, the prerequisite met): Arena::release_ended_off_phase_locked_ -- at a
  region's program allocation (t_pool_class not Off, the region's thread, no OffProgram scope open) after an Off
  block was carved (StageRegion::off_unreleased, set by note_pool_block for an Off carve), every Off-filed block of
  the region (block_class) that is CACHED is retired from the pool as drain_pool_caches_locked_ retires a finished
  pool's block (fenced on every pool stream, marked retiring and uncached -- its index entry stale, skipped by the
  reuse -- deallocated through deallocate_locked_, released when its events retire), its bytes taken off
  class_carved[Off] and counted off_released_bytes; an Off block still LIVE there is counted off_live_at_program
  and kept (the phases not disjoint). Run before the reuse loop, so a released block is never reused. Said on the
  plan-offsets-run line (off_released_mib, off_live_at_program); summed per op (record_stage_run). A capture that
  forbids the retirement defers it to the next program allocation. Admission is unchanged in this step (the sum):
  step 2 takes max(load, program) for a variant whose runs prove off_live_at_program 0. To test on glucose: a cold
  SDXL load (off-program 110.8 MiB) releases 110.8 MiB at the denoise's first program allocation, 0 live; no
  overdraft; MOSS merges (154-175 MiB) likewise.
  AUDIT 1 (54eff609): no memory-safety hole (the retired block cannot be handed out: uncached, its index entry
  stale; release_immediate_locked_ erases a retiring block and releases its span; the fence the same as a retired
  pool's). Two medium: (a) THE RELEASE IS ASYNCHRONOUS: a cached block always has a stream use, so deallocate_locked_
  parks it behind events and the span returns at a LATER drain -- the program allocation that asks, often the
  region's own block (the stage's largest carve), still counts the load's bytes. So the stage's admission peak is
  NOT max(load, program) by this step: what it gives is the load's bytes back to the card for the rest of the stage
  and for every other stage once the load's GPU work retires. (b) The pass ran once: a block skipped (behind its
  events, live) was never released after. FIXED (this commit): a skipped block not yet retirable re-arms the pass;
  a live Off block freed and cached later re-arms it (note_off_cached_locked_, from free_pool_block_locked_'s
  same-stream cache and release_immediate_locked_'s); quarantine re-checked as drain does; the bytes counted only
  when the retirement took (a fence that cannot be recorded quarantines, held); stream_uses_ read by find, never
  at(); the counters on GET /plan (off_released_mib, off_live_at_program). The lane watermark drops with the
  release: the bytes are really freed (said in the header). STEP 2 RECONSIDERED: admission's max(load, program)
  would need the load's bytes free AT the program's first carve, i.e. its events complete -- waiting for them under
  the arena's mutex is the unbounded work the arena forbids, and a non-blocking drain right after recording sees
  them unfinished. Admission keeps the SUM (exact for the first carve); step 1's gain is the card's, not the
  stage's admission. Step 2 is WITHDRAWN unless a stage-side wait (the stage thread, before its first program
  allocation, synchronising its own stream after the load -- no lock held) is shown cheap: to measure (the load's
  tail of H2D work) before any change.
  AUDIT 2 (f21c8c84): no correctness bug. FIXED (this commit): MEDIUM -- an Off block no stream used (no
  stream-use record: a host-only temporary) re-armed the pass forever; it is now retired at once (nothing to fence:
  deallocate_locked_ releases it). LOW -- a live Off block counted once (Carver::counted_live), not at every pass;
  an abandoned device returns before counting anything. Noted: a load temporary freed one by one during the program
  re-arms once per free (a scan of block_class each) -- bounded by the stage's own Off blocks.
  READING 12-24 16:58 (build 87d69182, the repro): denoise_base 7 runs off_released 110.8 = declared 110.8, live 0;
  h3_text_encode 31.9 = 31.9, live 0; moss_dit_sample off_program_peak 172.1 MiB, off_released 0.0, live 0 -- the
  MOSS merge's scratch is already gone: retire_merge_scratch (moss_pipeline.cpp) retires the whole execution pool
  after the merge and waits for it to settle (settle_wait_all), before the first forward, so E36's pass finds no
  cached Off block. STEP 3 (OPEN, duplication -- owner rule: one mechanism): two mechanisms release a load's
  scratch, MOSS's bespoke synchronous pool retire and E36's general asynchronous release. E36 tracks Off blocks
  only in a stage's region (StageRegion::block_class), and a stage with no plan yet has none, which MOSS's retire
  also covers; unifying needs the Off-phase release without a region (the class kept per pool block), then
  retire_merge_scratch reduces to E36's release plus, if step 2's stage-side wait proves cheap, that wait -- whose
  first measurement is exactly retire_merge_scratch's settle_wait_all (to time it: its log line gains the wait's
  ms).
  STEP 3 DONE (this commit): the load phase's mark moves from the region to the pool block -- PoolBlock::off_phase
  (the OffProgram scope's phase, set at the carve: inside the scope, on the stage's thread when the pool has a
  region) and off_counted_live; PrivatePool::off_unreleased / off_thread re-arm and gate the pass (since: PrivatePool::off_armed, below). One record now
  serves both users: the reuse's segregation (StageRegion::block_serves takes the block's off_phase; Carver keeps
  only the class, for the region's accounting) and the release, which walks the pool's own blocks and runs with a
  region or none -- a stage with no plan yet releases its load scratch at its first program allocation too (it held
  it to the stage's end before: no region, no release). The region, when there is one, keeps its counts
  (off_released, off_live_at_program, the Off class's carved bytes). MOSS's retire_merge_scratch is REMOVED: its
  merge and pull-back run in OffProgram scopes, so their blocks are marked and released at the first forward like
  every family's load scratch (it retired the whole execution pool, ending a region it found, and waited
  synchronously -- settle_wait_all -- which a plan funding the merge beside the pool, E35, no longer needs: the
  release is fenced on the lane's stream, whose pull-back had already finished, so the events have retired).
  AUDIT (ed021e9c): no high. FIXED (this commit): MEDIUM 1 -- a block marked in a load phase whose ask the region
  filed run-only (a region failed or retired: the class branch skipped) was refused to its own phase's later asks,
  more growth during a load; block_serves now lets a marked block serve its own phase's asks whatever their class,
  and an Off ask only a block of its phase. LOW 3 -- a pool-wide off_thread (last carver wins, a pass over every
  thread's blocks): each block keeps its carving thread (PoolBlock::off_thread) and a pass releases only the
  calling thread's, another thread's cached block keeping the pool armed for its own. LOW 6 -- the pass scanned
  every pool block: the pool keeps its load blocks' set (PrivatePool::off_blocks, erased wherever a block leaves
  the pool), the pass walks only it. LOW 4/5 -- the release gives back the carved bytes of the class the region
  actually filed the block in (Off, or run-only when its record failed), and a failed record erases any stale
  entry at that address. NIT -- a 124-column comment. MEDIUM 2 (the retire's removal untested) is the next
  reading: a MOSS LoRA merge then its first forward on glucose -- released bytes, no overdraft, the same thread
  (load_dit runs on the stage's thread, as the first forward: the stage body calls both); merge and sampling now
  one region (retire_execution_pool's re-offer, written for MOSS, is generic: its comment no longer names MOSS).
  AUDIT (ce0f2f9c): no high. FIXED (this commit): MEDIUM + LOW -- with the thread gate gone, any thread's program
  allocation ran the pass while the pool was armed, and another thread's cached (or quarantined: permanently) load
  block re-armed it, so a worker's every allocation rescanned under the lock. The pool now keeps the ARMED threads
  (PrivatePool::off_armed, a few entries: a carve or a re-cache arms the block's own thread); a pass runs only for
  an armed caller, disarms it, walks only its own blocks, and re-arms only it (blocks behind events or
  capture-deferred). Another thread's blocks are neither walked nor re-armed by it. LOW -- the release comment named
  the wrong case for a run-only filing (a failed record leaves no entry: its run-only carved bytes stay counted,
  overstated, never under, as the file's rule). NIT, noted: a std::thread::id may be reused after its thread exits
  -- a release by the new thread is still a program allocation's, correct.
  AUDIT (92fe1771): MEDIUM, FIXED (this commit) -- arm_off's push_back was a new throw point after the carve's
  ++live_blocks, whose catch does not undo it (a pool that could never close). The armed threads are now a fixed
  array of 8 (PrivatePool::off_armed, off_armed_count), arming noexcept: no allocation where a carve or a free has
  no way back; a pool shared by more loading threads than that keeps the extra ones' blocks cached, held to its
  end. That also closes the LOW (a failed re-arm on a cache left a block unreleased). LOW, kept as designed: a fence
  that cannot be recorded leaves its block cached for the pool's life ("held", the drain's own rule). NIT: the
  earlier lines naming off_unreleased point here.
  AUDIT (63076c9f): no medium. FIXED (this commit): LOW -- a dropped arm (a loading thread past the 8) was silent;
  counted (PrivatePool::off_arms_dropped) and said on the pool's [pool-refusals] line ("load-release arms
  dropped=N"), the line now written for a pool with any. LOW, kept: such a thread's blocks are held to the pool's
  end (a stage's loads run on its own thread; none expected).
  CLOSING READING ON GLUCOSE 17:18-17:21 (build 1e1aa546 = c962fcc4, the 15-job repro set): 15/15 ok; every load's
  scratch released at its program's first allocation, exactly its declaration, none live: denoise_base 7 runs and
  cohort_base 110.8 = 110.8 MiB; the MOSS LoRA merge (moss_dit_sample_hires, merging=true) 172.1 = 172.1 MiB --
  the generalised release replacing retire_merge_scratch, with no overdraft. 0 overdrafts, undeclared, overdrawn,
  held, conflicts, unscoped inputs, lost walks, plan-proof failures, discards, dropped arms or [error] lines. Step 2
  (admission by phase) stays WITHDRAWN: the release is asynchronous by design and the plan funds the sum, never an
  under-count. E36 CLOSED (12-24 17:21).
  AUDIT 3 (d3570e2a): no high. FIXED (this commit): MEDIUM -- drain_pool_caches_locked_ read stream_uses_.at() for
  a cached block (the invariant that every pool block has a record holds -- allocate records each new span -- but
  the drain now reads by find and skips the fence for a block without one, as the release does); LOW --
  counted_live resets when the block is cached again (live at a later program allocation counted again); NITs --
  the escapes comment says an accumulator asks a tail of 1 for its last pass; the if/try is braced.
  E51 READING ON GLUCOSE 16:30 (build 5434d05f, the repro set): the compiler change alone did NOT reshape the MOSS
  loop -- sampler_steps still "count 4 (traced 4), head 2 middle tail 0" (plan_eval_bench --loops over the live
  store). The tail it asks cannot fit: MOSS's plan replays FOUR steps with the first-block cache (moss_pipeline.cpp:
  the first, cache made, and three that compare), and a head of 2 with a tail of 1 needs h + t + 2 = 5 passes, so
  decide() falls back to tail 0. FIX (this commit): the replay walks FIVE steps with the cache (the first and four
  that compare), so the loop compiles with a tail for the last step's output; the planning cost one more Meta DiT
  step (the plan build, not the run). Without the cache it walks two, each its own body (the role mapping walks a
  run's first and last on them), unchanged. E36 on the same repro: 8 cold SDXL loads each released exactly their
  110.8 MiB at the program's first allocation, off_live_at_program 0; the repro's 15 jobs clean (0 overdrafts,
  undeclared, overdrawn, held, conflicts, unscoped inputs, plan-proof, discards, [error]); the perfect walk over
  the new store 125 walks, 11,956,115 allocations, 0 cursor defects.
  AUDIT (8e96bc8e): no medium or high (nothing else assumes four replayed steps: fbcache's rails, total_steps,
  scale_denoise_plans' forward scaling, the hires and edit denoise all follow the replay's own count). FIXED (this
  commit): LOW -- StageCursor::planned_pass tested the head before the tail, so a run of 2 steps walked its last step
  on head pass 1, not the tail; the tail is now tested first for any pass after the first (a short run's last pass
  is its output's, the first pass always the head's); NIT -- the escapes comment's loop shape is the pre-fix one.
  E51 READING 2 ON GLUCOSE 16:37 (build b4ab35ea, the repro set): the loop now compiled "count 5 (traced 5), head 2
  middle tail 1" and the cursor's walk was clean (103 walks, 11,595,054 allocations, 0 defects), but SIX
  moss_dit_sample runs of 8 steps met CONFLICTS (3 each): "site 394 aten::empty_strided ... meets site 385 aten::add
  (the step's update), placed ... at pass 6 body 5; at sampler_steps 7/8->4". ROOT CAUSE, the fold itself: the
  update is carried one pass on (made in pass p, freed in p+1), and the offsets lay so short a loop pass by pass (no
  steady window: prologue 1 + epilogue 1 fill a middle of 2, plan_offsets geometry()), each pass's update at a place
  the NEXT planned pass reads. A run of 8 has a middle of 5 passes walked on the planned middle's 2 (fold % 2): its
  last middle pass is planned pass 2, whose update sits where planned pass 3 reads, and the tail (planned 4) reads
  where planned 3 put it -- a middle of the other parity meets the tail's input, at ANY tail. No fold of a count
  onto a representative replay keeps every carry where its next pass reads it (start-aligned breaks the tail's
  join, end-aligned the head's); tail 0 hid it as a hold (E51's first form), tail 1 shows it as a conflict.
  DECISION (research: every other family -- SDXL sampler.cpp, Anima, H3 minimax_h3_pipeline.cpp, LTX -- traces
  its run's own step schedule, run count = planned count, never folded; only MOSS replayed representative steps;
  the day's logs: folded > 0 on moss_dit_sample only): MOSS's plan traces the run's own schedule, every step as
  the run does it -- the negative branch on the steps the run guides (not on every pass), a scheduled prompt from
  its step on (no "unreached" pre-pass), the first-block cache's real warm-up and last step -- and the distilled
  8-step sampler likewise, now a plan_repeat step loop as every sampler's. The key already holds the step count
  (moss.<pass>.steps), so each count is its own plan and its run walks it pass for pass. The cursor's fold
  (StageCursor::planned_pass, both its middle fold and the no-middle role mapping) is REMOVED: a loop whose run
  count is not the plan's loses the walk with its reason ("loop X runs N passes, its plan M"), never a guessed
  placement; the folded counter goes with it (StageRunCounts, the plan-offsets-run line, GET /plan). COST: a MOSS
  trace walks every step, ~40 ms a step (today's 5-step traces 195-249 ms) -- a 28-step plan ~1.1 s, a guided one
  ~2 s, as SDXL's 1.1-1.5 s plan builds; each key traced once (memo / template answers after). The 5-step replay
  (8e96bc8e) and the short-run tail-first mapping (89cfc8b2) are superseded by this. FOLLOW-ON (R3/E37 scope): a
  steps symbol for MOSS as SDXL's (sdxl_resource_plan.cpp: steps_size, PlanRepeatCount), so one template covers
  every count.
  AUDIT (c3c99fa9): MOSS change clean (meta and run share one denoise lambda, index / guides / pick identical; the
  cache's warm-up and rail now the run's; no unused code). FIXED (this commit): MEDIUM -- the fold had a SECOND user
  my research missed (the day's logs showed folds on MOSS only, as no training job ran): the SDXL training latent
  cache's encodes, traced as ONE pass (sdxl_vae_resource_plans' `repeat`) and run as one pass per image; with the
  fold gone every such stage would have lost its walk at pass 0. The passes are truly independent -- each image's
  latent goes to the host in its own pass, nothing carried on the card -- so the run DECLARES it:
  fb::RepeatPasses::Independent (plan_access.hpp), carried to the cursor (stage_cursor_begin_loop's `independent`),
  which walks every pass of such a loop on a plan of ONE pass; any other count mismatch still loses. A declared
  contract at the one site that knows it, never an inferred fold. LOW -- MOSS's scale_denoise_plans /
  denoise_forwards REMOVED: the trace now walks the run's own forwards, so the scale was 1 for Euler-class samplers
  and WRONG for Heun (2N-1 traced forwards over N counted: compute understated by half) and for a distilled run cut
  by its step codes; the plan's compute, invocations and forward count are the trace's own. LOW -- stale comments
  (walk_loop, moss_pipeline.hpp, the MOSS denoise finish, image_family_resource_plan.cpp). NIT, noted: the distilled
  sampler runs min(steps, step codes) while the key holds the request's steps -- the trace's loop count is the run's,
  so the walk agrees; a request asking more steps than the distillation has is silently cut (pre-existing; a
  request-validation question for the owner, not the plan).
  AUDIT (fc8dff88): CRITICAL, FIXED (this commit): Frame's new `independent` member sat before `pass`, so
  Frame{kNoIndex, 0, node, passes, -1, independent} put -1 into the bool -- a narrowing error under -Werror, and
  had it compiled, every loop would have taken the one-pass walk (the mismatch check silently gone). `independent`
  now follows `pass`, the initializer's order. LOW -- plan_eval_bench's direct begin_loop call (EXCLUDE_FROM_ALL in
  the main build, built here) passes false: the bench walks the program's own counts.
  CLOSING READING ON GLUCOSE 16:55-16:58 (build 87d69182 = d8d52960, the 15-job repro set, image_workers 4): 15/15
  ok; MOSS's loops now compile on the run's own count -- "count 30 (traced 30), head 7 middle tail 1" (a guided
  30-step job: the cache's 4 warm-up steps and the rails make a longer head) and "count 8 (traced 8), head 2 middle
  tail 2" (the distilled sampler, now a plan_repeat); all 8 moss_dit_sample runs conflicts 0, held 0, lost 0; a
  second 1024x1024 MOSS job answered template+verify. MOSS traces of the full schedule took 269-311 ms (the 5-step
  replays 195-249 ms: the cost estimate of ~40 ms a step was the replay's setup, not its steps). 0 overdrafts,
  undeclared, overdrawn, conflicts, unscoped inputs, lost walks, plan-proof failures, discards or [error] lines in
  the window. The perfect walk over the new store: 188 walks, 16,378,490 allocations, 0 cursor defects. E51 CLOSED.
- [ ] **E37** (FOUND 12-22 21:13, the P3 reading; DIAGNOSTICS 8e1b9788 + edbf043a, built, to deploy) **A funded stage
  failed plan_overdraft on granule slack.** Job 35754000 (LTX video, 5080, ltx_dit_sample, 20:30:00): a 520 KiB
  transient ask refused "after reclaim: funding the span and its edge granules passes the budget" with held
  15,812,526,080 against budget 15,810,428,928 (2 MiB over). The stage was INSIDE its plan: claim 4,000 MiB
  workspace, its peak 2,323 MiB, unspent 1,871 MiB. What took the card past its budget is GRANULE SLACK: the
  workspace band's funded spans held 2,369 MiB of bytes but covered 4,439 MiB of 2 MiB granules (durable: 11,353
  in 11,373 -- tight). execution_held_locked_ takes per band max(bytes + unspent claims, granules), so 2,070 MiB of
  part-filled granules outweighed every byte the plan funded. The same card at 18:27 (ltx_text_encode) held
  workspace 1,361 MiB in 1,363 MiB of granules: the slack is not a constant of the card, it is made by a stage
  (or by what it follows). The job was retried and then cancelled by its user while waiting (55 s); the one
  `[error]` failure this boot, the first `plan_overdraft` failure in the logs since 12-18. Admission funds BYTES
  (a plan's figure, the claim's unspent) and the card refuses on GRANULES; nothing between them charges a stage
  for the granules its spans leave part-filled. The log could not say who held the slack: granule figures are
  printed only on a refusal, with no holders. DIAGNOSTICS (first, the cause before the fix): every
  `[execution-fit]` line now carries granule_slack_peak_mib=durable/workspace (the card's slack, sampled after
  every charge and every refund into every open claim, so each stage's line shows the worst slack while it ran),
  and the edge-granule refusal names both bands' slack holders (per owner and resource: each span's share of its
  granules, a granule split among the spans funding it, less its bytes; the 8 largest; built at most once a
  second a card, so a ladder's quiet probes reuse it). AUDIT (8e1b9788, sonnet): MEDIUM the slack was sampled
  BEFORE the charge, missing the refused state -- fixed, sampled after; MEDIUM the holder walk ran on every quiet
  ladder probe under mu_ -- fixed, paced; LOW refunds raise slack unsampled -- fixed; LOW only the refused band
  listed though either band's floor can refuse -- fixed, both named; LOW three hand-written granule walks --
  fixed, one for_each_granule_; NIT integer shares -- fixed. AUDIT 2 (edbf043a): MEDIUM a cached text could omit
  the refused span -- LOW a claim opened between charges began at slack 0 (claim_execution samples it) -- LOW
  eighteen hand-written granule covers and walks left (the owner's rule: every case) -- fixed in 59faf457: ONE
  GranuleRange (granules_of_(base, end), iterable by granule address) at every site, the bodies unchanged.
  AUDIT 3 (59faf457): all eighteen sites equivalent; MEDIUM the cache key (spans, bytes, granules per band) could
  match while the holders differ -- a key exact enough would never hit on a ladder's probes, so b17b92b7 drops
  the cache: a refusal only MARKS the granules' cause (last_refusal_on_granules) and the line that reports it
  (VmmSpace's own when not quiet, else the allocator's standing refusal through Arena::refusal_cause, one place
  for both its sites) names the holders by one walk of the card as it stands. NEXT: deploy (ends
  the hold; a defect found), read which ops' execution-fit lines carry slack, then design the fix where the slack
  is made (a placement that packs a band's spans into shared granules, or admission that charges a stage's
  granule footprint): decided on the measurement, not before.
  FIRST DATA (12-23 09:07, 4cc01754; the P3 reading of 09:2x): of 5,966 execution-fit lines this boot, 5,958 show
  workspace slack under 50 MiB, six 50-78 MiB (MOSS DiT and VAE stages on cuda0), and ONE stage made 833.9 MiB
  (the next stage's line carries the same card peak): job 35768064 ltx_dit_sample on cuda0, 536x536 x 121 frames,
  a remembered template answer. Its holders at its first overdraft: its own 456 workspace spans, 1,148.2 MiB in
  bytes with 630.2 MiB slack (each other holder under 3.1 MiB, the durable band tight). The same shape and card at
  01:46 and 02:27 peaked 1,019.4 MiB, exactly its simulated pool, under the same plan (1,148 MiB, the 128.6 MiB
  unspent every cuda0 ltx_dit_sample run leaves; cuda1's 64.4 MiB): this run peaked 1,182.3 MiB, about 163 MiB
  more, and its offsets region was identical (matched 174,450, unplanned 0, off_program 0, retries 0), so the
  extra bytes and the slack are both in its spans outside the region. What was different: the stage evicted the
  13.9 GB H3-DiT to load LTX-DiT cold (reserve evict at 09:07:38.937; cuda0's workspace territory 1,226 MiB with
  0 idle at 09:07:25, so its spans funded by crossing granules from the durable band: xband +610 in that minute,
  the largest of the window), and the card was at sw_power_cap during its compute. The cause (which allocations
  sat outside the pool the plan simulates, and why they did not share granules) is not in the info log: the
  holder list names owners, not the spans' places. NEXT: a diagnostic that at a stage's first overdraft lists its
  workspace spans' VA runs and granule counts (where they lie against the band frontier and the vacated H3 span),
  then the fix where the extra spans are made. Rare (1 in 5,966 stages), never a failure this boot.
  READ FURTHER (code, 12-23 09:4x): each Arena::allocate outside a private pool is its own VMM span (VmmSpace::alloc
  per allocation), and EVERY free records an event on each stream that used the span (stream_uses_ holds the
  allocating stream itself) and waits in pending_blocks_ -- still funded, its VA held -- until the card has run
  past it; nothing reuses a pending block. So a stage's held bytes are its live bytes plus what the CPU has freed
  ahead of the GPU, and a pending span's VA is not reusable, so the next allocation takes fresh VA (granule slack).
  One cause would make both of this run's symptoms; the card was at sw_power_cap (a slower GPU, a longer CPU
  lead). RULED OUT: a capture deferring frees (the process-wide capture gate) -- LTX's graph is off by default
  (LtxConfig::cuda_graph), no training ran, gemma4 is not on glucose. DIAGNOSTIC (written): Arena::pending_bytes_
  changes only through pending_add_locked_ / pending_sub_locked_, which mirror it lock-free into the space
  (VmmSpace::note_pending_free_bytes); every open claim samples it with the slack (note_claim_peaks_locked_, the
  renamed note_slack_peak_locked_), and `[execution-fit]` adds pending_free_peak_mib; the first-overdraft line adds
  the owner's spans' VA runs, the granules they touch, its retiring (fenced or vacant) spans and the card's pending
  frees. The 5,966 normal stages then show whether pending frees are ever large, and the next overdraft or slack
  peak shows whether they caused it.
  AUDIT 94701b83 (Sonnet, 12-23): no CRITICAL/HIGH/MEDIUM (every pending_bytes_ write through the helpers, the
  clamps kept, the mirror a relaxed store under the arena's mutex only, the walk on the first overdraft only). LOW
  -- pending_peak sampled only at charges and refunds missed a burst that drained between them: FIXED, the space
  keeps the highest value since its last sample (arena_pending_high_, a lock-free max at each change, exchanged
  for the current value by note_claim_peaks_locked_), sampled also before a claim opens (the earlier high goes to
  the claims already open) and at its release. NITs FIXED: the abandon reset's by-value subtraction commented;
  the granule walk's reliance on funded_spans_'s base order said.
  MORE DATA (12-23 09:17-09:20, the 09:24 prod sweep; 4cc01754): THREE more overdrafts on cuda0, all
  moss_text_encode on remembered answers (plan 266-268 MiB workspace): 35768365 (09:17:08, 9,347,584 B over in 37
  allocations, workspace slack peak 219.7 MiB), 35768472 and 35768471 RUNNING TOGETHER on two lanes (09:20:26;
  48,480,768 B in 235 and 1,185,280 B in 8; the card's workspace slack 1,347.0 MiB). Each time the overdrawing
  stage's OWN spans hold the slack: 35768471's 379 spans hold 268.1 MiB of bytes and 686.7 MiB of slack (1.8 MiB a
  span: nearly every span alone in its granules), 35768365's 123 spans 266.1 MiB with 154.5 MiB slack; every
  other holder under 15 MiB. So since 09:07 cuda0's workspace allocations land scattered, one granule run each,
  where through 09:06 the same stages packed (slack under 8 MiB). Four overdrafts in 13 minutes, all cuda0, after
  one in the 7.7 hours before: a state the card entered, not a per-stage plan error. The diagnostic (94701b83,
  4fd34944: the spans' VA runs and granules, retiring spans, pending frees) is built for exactly this reading;
  deployed as soon as its build and audit pass.
  AUDIT 4fd34944 (Sonnet, 12-23): no CRITICAL/HIGH/MEDIUM; the CAS max correct, the sample before the emplace on
  the success path only. LOWs FIXED: the race comment said a rise could be lost (it is only delayed a sample:
  reworded); the mark reset from a relaxed, possibly stale load (now release/acquire, the exchange acq_rel); the
  opening comment said "never to this one" though a rise during the admission is the new claim's (reworded). NIT
  FIXED: release_execution samples only when the claim exists. Kept: the empty CAS loop body (the idiom).
  AUDIT b36488e9 (Sonnet, 12-23): no CRITICAL/HIGH/MEDIUM. LOW -- the acquire/release orders do no work (the
  atomics publish nothing; a store-then-load is not ordered by them; the CAS, the exchange and the closing load of
  the current value make a rise at most a sample late under any order), so the note above overstated them: FIXED,
  relaxed throughout with that reasoning at the notifier. LOW -- the race comment named only the CAS retry, not a
  CAS skipped on a stale mark (recovered by the closing load): FIXED. NIT -- one load left relaxed among acquires:
  moot, all relaxed.
  AUDIT 207f70e3 (Sonnet, 12-23): no CRITICAL/HIGH/MEDIUM. LOW -- "at most a sample late" held only while the
  rise persists: a stale read of the mark skips the CAS, the drain lowers the current value before the next
  sample, and a short burst is lost: FIXED, the mark's operations sequentially consistent (one total order: the
  notifier's read of the mark either follows the sampler's exchange and raises the reset value, or precedes it
  and the exchange returns a mark at least that high), the reasoning at the notifier. NIT -- a garbled comment
  tail: FIXED.
  AUDIT 3fe801e0 + 148092aa (Sonnet, 12-23): no CRITICAL/HIGH/MEDIUM; the SC argument confirmed, no interleaving
  (two notifier calls, the CAS loop's retries) loses a rise. LOW -- the comment's "reset value, below bytes" and
  "what the exchange returns" were loose (the reset value can be at least bytes; it is the first exchange after
  the load that returns the mark): FIXED, reworded. NITs FIXED: the closing load's purpose said; "the four
  operations" corrected; the store's cost (a full fence, under the arena's mutex) said. Kept: the overdraft
  line's read in the same order as the rest (a cold path; consistency). Comments only: the binary being built is
  unchanged by them.
- [x] **E38** (CLOSED 12-23 05:13: on 4cc01754, 3.7 h from cold, run_verify_answers 166, run_verified 107, misses 0,
  unsettled 0; moss_dit_sample 1.7 R3 a key against ~29 a key before E38, the recurrence on existing keys gone, R3
  following the new-key rate as the proof below asked; 0 discards, 0 settle differences in 11,222 checks, 0
  overdrawn in 837 served. run_verified (runs) and run_verify_answers (evaluations) count different things: an
  answer made at admission for a card that does not run it settles nothing, and one remembered answer verifies at
  each of its runs. FOUND 12-22 21:13, the P3 reading) **R3's range rule cannot settle on a continuous size:
  items 5 and 9 wait on record values.** CORRECTION of the 19:13 reading: MOSS's R3 is NOT two traces per new key. From
  19:13 to 21:13 moss_text_encode gained 10 keys and 111 R3 traces, moss_dit_sample 5 keys and 144: the traces
  recur on EXISTING keys. This boot's R3 reasons (log, both cards): moss_dit_sample "a division entry" 729,
  moss.latent_h outside its verified range 453, moss.prompt.0.tokens 206, moss.latent_w 203, prompt.1.tokens 88;
  moss_text_encode division entry 145, prompt.0.tokens 101, prompt.1.tokens 47. r3_symbol_missing (plan_cache.cpp)
  traces any value outside the hull of the variant's verified values. For a size drawn from a wide distribution
  (prompt token counts, MOSS's free aspect sizes) a run sets a new extreme with probability about 2/n after n
  runs (record values of an i.i.d. sequence: P(new max or min at n) = 2/n), so a key's range traces fall only
  harmonically, per variant (new variants -- moss_dit_sample 228 for 142 keys -- start empty), four range symbols
  at once: ~27 runs a key today gives 4 x 2/27, the order of the 8-12% read. The rule settles fast on discrete
  values (steps, fixed sizes: the owner's 12-18 premise) and never on these. RESEARCH: PyTorch's dynamic shapes
  make a compiled graph valid for every value its recorded GUARDS admit, [-inf, inf] unless `mark_dynamic(min,
  max)` narrows it; a value recompiles only when it breaks a guard, never for lying outside the values seen
  (docs.pytorch.org dynamic_shapes_core_concepts: "by default ... it can range from [-inf, inf]", the x > 5
  guard example). JAX export states the same contract: an export with symbolic shapes produces the native result
  for ANY concrete shape fitting the symbolic spec and its constraints (docs.jax.dev/en/latest/export/
  shape_poly.html). Both can because every concretisation of a symbolic size is itself a guard; ours keeps the
  hull because a host-side read the expressions missed (a branch on a size the trace never saw: E9, E10, E18's
  frozen numbers) is not trusted past the values verified (safety (d)). WHAT WE HAVE THAT THEY DO NOT NEED: the
  run itself is checked. Since 9f(B), every region run walks the stage's real program allocations through the
  StageCursor against the variant's offsets (matched / unplanned / conflicts / undeclared / overdrawn): a run at
  value v that matches its plan in full IS a verification at v, by the card's real program -- what a Meta trace
  checks, at no cost. DESIGN (to implement next): R3's range and division gaps may be answered "template, verified
  by its run" when the variant is PROVEN (9f(B)'s proof: runs >= the rule of three, 0 defective, not revoked);
  the binding is held with the run and, on a run that matches in full, enters the variant's verified set exactly
  as r3_pass does after a trace (stored with it); a run that does not match is defective (9f(B) already revokes
  serving on it) and the value is marked so its next request traces. The values rule (kR3Values distinct values)
  and every unproven variant keep the trace. Cost of being wrong: a run outside a hidden threshold overdraws its
  funding -- admitted when the card has room (an `[execution-overdraft]` warning), refused otherwise (one failed
  attempt, retried with a trace) -- the same bet serve_proven already makes on residuals; never a wrong result
  (the plan governs memory, not values). To settle in the implementation: the binding's path to note_variant_run,
  where the pending value lives (the variant state, under entry->mu, not after the lock), and the store's record.
  IMPLEMENTED 43e02466, REDESIGNED by two audits (d76b8c4f, 46fc56a7). AUDIT 1 (sonnet, 43e02466): HIGH a
  partial run verified (nothing said the stage completed); HIGH each region verified the whole run, though one
  cursor walks several (MOSS closes its pool between the merge and the sampling); MEDIUM unmatched allocations
  (run_only) ignored; MEDIUM the values rule bypassed and one run counted as proof; MEDIUM answers whose run can
  never report; MEDIUM the miss's generation bump swallowed in-flight discards; MEDIUM would_trace disagreed with
  plan_stage; LOWs. AUDIT 2 (d76b8c4f): HIGH `completed` read from std::uncaught_exceptions was always true (the
  runner catches every stage failure inside the offsets' scope); HIGH a stage input taking a site kept to the end
  counted in to_end, never in run_only: a false miss; MEDIUM disturbances (other threads', retried allocations)
  read as misses; MEDIUM a declared run-only peak read as a miss; LOWs. THE DESIGN AS BUILT: a template answer
  whose only R3 gap is a symbol's range, a division entry or a loop count class goes without the trace
  (template+run-verify) when run_verifiable holds: kRunVerifyRuns = 3 clean region runs (the rule of three), none
  defective, never revoked, no run miss, no run-only peak in its clean runs (residual_max 0), and every symbol's
  VALUES rule met (the second value proves a size not frozen, and only a trace that agreed may give it); and only
  an answer a run will check -- one plan whose offsets make a cursor (pool_bytes, the source's own workspace
  figure), never a coverage probe's, never a periodic check. would_trace uses the same gate. The answer's
  StageOffsetsSource carries a RunVerification (bindings, the evaluation's Signature) to its StageCursor. EVERY
  region that walks the cursor adds its verdict when released (plan::region_verdict: DISTURBED first -- its
  bookkeeping failed, another stream or thread, a fenced range, a refused region block, a retried allocation, a
  run past its funding; then MISSES -- a conflict, a lost walk, an unplanned put-back, a held range, a peak past
  the declared terms, an allocation no planned site took, a run-only peak, a loop the plan lacks; else PROVES when
  it walked the program) and counts open from StageRegion::on() to its release. Planned instances the run did not
  make are allowed: MOSS DiT's first-block cache skips planned instances in 38% of its clean runs (measured, 400
  runs) -- an over-plan, never an under-fund, while R3's object, the under-plan (a frozen size, an untaken
  branch), always shows as an allocation no site takes. The runner says the stage's success itself
  (StageOffsetsRun::note_attempt at each run_and_finish, note_success on its success path); after the offsets
  close, settle_run_verification decides once: VERIFIED (one attempt that succeeded, no region open, one or more
  proved, none missed or disturbed) -> r3_pass, as a trace's agreement; MISSED (a completed stage a region of
  which left its plan) -> store::VariantProof::run_misses (stored), the variant's gaps traced from then on, its
  remembered answers awaiting a run withdrawn at the memo (run_verify_withdrawn); anything else unsettled.
  One state_of (address or body digest) serves the memo check, the verdict and note_variant_run's proof. GET
  /plan: run_verify_answers, run_verified, run_verify_misses, run_verify_unsettled; the [plan] line's outcome
  template+run-verify with the gap as its reason (said_reason, one sanitiser for both paths). PROOF TO READ on the
  deploy: MOSS ops' R3 full traces per hour fall toward the new-key rate, run_verified >> run_verify_unsettled,
  run_verify_misses 0, 0 discards, 0 settle differences, 0 overdrawn.
- [x] **E39** (CLOSED 12-24 16:3x: every overdraft of the day was recorded and attributed (its holds line, its finished-over-plan line, the stage's execution-fit), none unrecorded) (FOUND 12-23 00:3x, reading E37's new lines) **Unrecorded stage overdrafts on prod traffic: the P3
  method never counted them.** The P3 reading counted `overdrawn=1` (a SERVED region's overdraft, 9f(B)) and
  discards; an `[execution-overdraft] ... kind=` warning on a stage that ran on a fresh trace, a memo or a
  template answer was in no count. Every one since 12-21 (all glucose; job: op, card, kind, over plan):
  35723529 moss_dit_sample cuda1 workspace 10,245,120 B in 2 allocations (plan 723,517,440; 12-21 21:59);
  35728081 moss_text_encode cuda1 workspace 65,024 B in 1 (plan 320,864,256; 12-22 01:00); 35735175
  moss_dit_sample cuda0 workspace 8,287,232 B in 1 (plan 687,865,856; 12-22 07:59); 35746721 moss_text_encode
  cuda0 workspace 60,416 B in 3 (plan 182,452,224; 12-22 15:50); the two LTX ones (E37); and E40's ten. MOSS: 4
  in roughly 5,000 MOSS stage runs -- a rare path, not a constant term. Which answer each stage ran on is not in
  the info log (the `[plan]` and `[plan-offsets-run]` lines are debug), so the four cannot be attributed after
  the fact. METHOD FIXED NOW: the P3 reading counts `grep -a 'execution-overdraft.*kind='` per op (the stage's
  `[stage-plan]` op joined by owner) and every one is a defect. NEXT: the first-overdraft warning names the
  answer the stage ran on (outcome, variant, trace or memo) and its region's run counters, so the next MOSS one
  is attributable from the line itself.
  WRITTEN (f5d92c6e): StageResourcePlan::answer, set by plan_stage from the word its [plan] line said (PlanEnd::
  outcome; a probe's unremembered recursion keeps its own), and `[stage-plan] ... answer=<word> served=<bool>`
  (served: the region funded from its proof, 9f(B)). A memo hit said memo (until 12-23 05:3x, below); the
  region's counters stay on the debug run line. Audits: with E40's.
  GAP READ 12-23 05:13 (4cc01754, 3.7 h): answer= said memo 1,698, none 448, and NOTHING ELSE -- most stages are
  planned at admission (scheduler_driver's build, the job's resource_plans) and their own request hits that
  answer's memo, so "memo" named the stage's request, never what made its plan: the attribution E39 exists for was
  blind. FIXED (written 12-23 05:3x): every templated memo stores its plans named by the answer that made them
  (answered_as: trace, trace-shared, template, template+verify, template+check, template+run-verify), and a memo
  hit says `memo<word`. The exact tier's hits keep "exact-memo" (that word already says an exact trace made it).
  The field stays outside the store and every comparison.
  AUDIT 3b1b8a49 (Sonnet, 12-23): no CRITICAL/HIGH/MEDIUM; every remember site stamped with its line's word, no
  reader compares the field, copies unchanged. LOW (pre-existing) -- the answer left when a check's or
  verification's trace fails logged no outcome: uncounted, and `answer=-` on its stage: FIXED, its own word
  "template+trace-failed" (counted, documented with the outcome words, plan_cache.hpp). NITs -- the stale "a memo
  hit says memo" sentence: marked as history; a temporary string per memo hit: prefixed in place; a memo hit
  without a stamp fell silently to "memo": says "memo<unnamed" (none reachable today; one would name a new
  unstamped remember site).
  AUDIT 14c24938 (Sonnet, 12-23): no CRITICAL/HIGH/MEDIUM; every return of plan_stage_counted logs exactly once
  (the new line the first and only), probes counted apart, GET /plan passes any word. LOW -- the new word was
  listed under "answered with no trace" though its trace ran (counted in full_traces): FIXED, its own group
  ("answered after the verifying trace failed"). LOW -- the exact tier's failed check still said
  "exact-memo+check": FIXED, "exact-memo+check-failed", the same group. NITs kept (by design, as every answer
  path): a caller's finish callback that throws after the line is counted under the line's word; the warning
  with the exception's text and the outcome line both said.
  AUDIT 4a76a89b + 8736e6fb (Sonnet, 12-23): no CRITICAL/HIGH/MEDIUM (lifetimes literal, `fresh` empty exactly
  when the trace threw, nothing keys on the old word). NITs FIXED: plan_cache.hpp's two older lines past 120
  columns rewrapped; the outcome-word list (the E28 entry) names the two new words. Kept: the new exact word
  logs at info like "exact-memo+check" (a failed check is warned too).
  BUILD 24bcfe5a FAILED (-Werror=dangling-else on 14c24938's braceless if/else in plan_stage, which no audit
  caught and the earlier builds, stopped for the audits' fixes, never reached): FIXED c34c97ea (braces; the last
  plan_cache.hpp line past 120 columns rewrapped). BUILT c34c97ea, exit 0, plan_rules_check --only store PASSED.
  DEPLOY HELD with E40's fix: a deploy empties the plan store, restarting items 5 and 9's readings on 4cc01754.
  AUDIT c34c97ea (Sonnet, 12-23): behaviour unchanged, no other construct -Werror rejects in 4cc01754..c34c97ea.
  NITs FIXED: the header's ragged wrap; the two sibling `word`s named apart (traced_word); the memo prefix made
  idempotent (a plan already "memo<..." is not prefixed again; unreachable today).
  AUDIT 4f724ae0 (Sonnet, 12-23): no defect; the rename complete, starts_with C++20 (the target's standard).
  NIT FIXED: the guard's comment says it covers a re-entry no path makes today.
  BUILT 0129dd9e (exit 0, plan_rules_check --only store PASSED): E39's memo naming complete, audited five times,
  held for deploy with E40's fix.
  ATTRIBUTED 12-23 09:2x: the first overdraft since 12-23 00:42 -- job 35768064 ltx_dit_sample cuda0, workspace,
  36,007,424 B in 122 allocations, on a remembered template answer (the 08:18 [plan] line), its region clean: E37's
  first data (above), the same stage that made the boot's one large granule slack.
- [ ] **E40** (FOUND 12-23 00:3x, the same lines) **train_sdxl_segment's captured-graph pool outgrows its plan on
  every segment.** LoRA job 35757942 (SDXL, rank 16, 38 pictures in 9 buckets, 10 segments of 190 steps, cuda1,
  plan alternative checkpoint=0 graph=1 micro=0): every segment planned durable 11,976,835,072 B and went over by
  19,223,040 (4 segments), 59,386,880, 100,979,200, 101,470,720 (2) or 142,758,400 (2) in 21-25 allocations
  (40 MiB and 160 MiB spans); real peaks 6.86-6.98 GB against an identical plan. NOT granule slack (E37's walk:
  5-11 MiB). The job finished (rtt 488 s). Job 35655139 (12-20, same layout and alternative, 220 pictures in 12
  buckets) fitted every segment. What the code does: the plan's durable is the Meta replay's simulated pool
  (replay_training_plan: segment_pool_prewarm largest-first, then replay_segment_schedule in schedule order,
  each shape until it leaves the pool unchanged) plus the libraries' workspace; the stage runs everything --
  state, eager steps, each shape's first (eager) step, its captured second, its replays -- in the graph
  session's pool (CudaGraphSession::run_in_pool), prewarmed with the plan's workspace_prewarm. The spread
  between segments with one plan says the real pool depends on something the replay holds fixed. THE EXISTING
  DIAGNOSTIC CANNOT SEE IT: `[train-pool]` reads the stage's EXECUTION pool (execution_pool_block_sizes), not
  the session's, and is gated on `[training] pool_trace`, whose growth backtraces slowed a prod job (12-19,
  above). DIAGNOSTIC (written next): the stage's real pool read from the pool it ran in (the session's pool in
  graph mode, one Arena helper for both), and the plan's simulated pool kept by the plan, both logged as
  `[train-pool]` histograms at the segment's end whenever the real pool outgrew the simulated one -- one line
  pair per overdrawn segment, nothing otherwise, no switch. The next SDXL training job on glucose names the
  blocks the replay did not grow.
  WRITTEN (f5d92c6e, with E39's): StageResourcePlan::simulated_pool (replay_training_plan's whole Meta pool;
  Anima's component plans take it with the prewarm); Arena::pool_block_sizes(PoolId) (one locked walk, which
  execution_pool_block_sizes now uses) and CudaGraphSession::pool_block_sizes(); at the segment's end, before the
  commit and with the session alive, the real pool against the simulation SIZE BY SIZE (a multiset: every real
  block past the simulation's count of its size is `unsimulated`), logged as `[train-pool] side=stage-graph|stage`,
  `simulated` and `unsimulated` when any block was missed (every segment under pool_trace). AUDIT 1 (sonnet): MEDIUM
  -- the always-on block before commit() could throw and lose the segment: FIXED, guarded; LOW -- the field's
  comment claimed it is set after any answer (it is in the training trace's in-memory memo): FIXED, and
  plan_store::write_plan refuses a plan carrying one (unreachable: training requests are untemplated, never
  stored); LOW -- totals only, firing on an empty simulation: FIXED, the multiset, nothing against an empty one;
  LOW -- E39's merged text-embed stage kept the first answer: FIXED, every answer comma-joined; NITs (labels, the
  stale comment, include order): FIXED (b8b1ce14). AUDIT 2: no medium or high; LOW -- a comparison that could
  not be made left no trace: FIXED, warned (ede06b02); LOW -- exact size matching would be noisy if the arena
  rounded differently from the Meta pool: both align with the same rule (audit 1 verified), read on the first
  segment; NITs (an empty simulation is silent by design; answers never hold a comma) accepted, stated here.
  FIRST READING (12-23 00:45-00:53, job 35758969 on ede06b02, SDXL LoRA, 3 captured shapes per segment, 10
  segments, every one over its plan again): the real graph pool equals the simulation block for block (2,692
  blocks, 6.82 GB) EXCEPT six 512 B blocks and ONE BLOCK PER CAPTURED SHAPE of exactly [level-1 tokens, 5120]
  bf16 -- 41,943,040 B for 1024x1024 (4,096 tokens), 41,287,680 for 896x1152 (4,032), 40,468,480 for 832x1216
  (3,952): the size of SDXL's 640-channel GEGLU projection output. How many stay is the capture order: largest
  first leaves one (its block serves the smaller shapes, within pool_block_serves' 4x), ascending leaves all
  three (segments 0..200: 1; 1000..1200: 3). So each shape's warm-up or capture asks one GEGLU-sized tensor the
  Meta replay never asks. Which allocation it is the stack says: SELF-ARMING TRACE (written next) -- a segment
  that finds unsimulated blocks leaves their sizes on the run (TrainRun::unsimulated_pool), and the next
  segment's graph pool logs the first growth of each exact size with its stack and the blocks that could have
  served it (Arena::trace_pool_growth: a pool's traced sizes, each once; CudaGraphSession forwards it). Exact
  sizes in one pool: a handful of backtraces per job, never the 12-19 MOSS flood.
  WRITTEN (cca205c4). AUDIT (sonnet): MEDIUM -- a size the simulation ALSO grows (the six 512 B blocks) would
  log its first growth, a planned one, naming the wrong allocation: FIXED, only sizes the simulation never grew
  are traced (which growth of a shared size is the extra no order says; the 512 B extras are left untraced,
  stated); LOW -- the size was erased before the log was made: FIXED, erased once said; LOW -- a segment that
  missed nothing kept the last one's sizes, and a segment without graphs wrote its workspace pool's sizes:
  FIXED, a graph segment's word replaces the last one's, only graph segments write it; LOW -- arming comes after
  the first on_card (the pool is made there): accepted, the warm-up and captures it reads all come after; NIT
  (the arming warning inside the swallowing catch): the file's pattern, accepted.
  AUDIT 2 (2763de78): no medium or high; every LOW and NIT FIXED (next commit): a log that throws every time no
  longer retries under the arena's lock on each growth (one attempt per size); the run's sizes are cleared first,
  so a comparison that throws leaves nothing stale armed; the never-grown filter is a set, not a scan per block;
  a segment whose armed sizes never grew says so (`[train-pool] side=traced-not-grown`, Arena::traced_pool_growth),
  so a silent trace is not read as one that found nothing; <algorithm> included.
  AUDIT 3 (5a5d64ad): no medium or high. FIXED: the traced-not-grown line shared the comparison's try (its throw
  skipped the comparison) -- its own now; a segment that unwound kept the word armed -- consumed at arming; the
  erase written twice -- once, before the record; the two `if (session)` blocks -- one.
  AUDIT 4 (43b5982f): no medium or high. FIXED: the traced-not-grown read that failed was silent -- warned.
  BY DESIGN, stated: a traced size is spent on its first growth even if that allocation then fails and is
  retried (one attempt; the plain growth record follows any retry); a segment without graphs leaves the word
  alone (graphs are the committed plan's, one decision per run); a block's span is the aligned request
  (the unsimulated histogram matched the simulation block for block), so the armed keys match the asks.
- [ ] **E41** (FOUND 12-23 13:2x, the P3 reading below) **a CPU-prepared input kept to its stage's end is funded by
  nobody in a served plan.** Job 35773797, sdxl_vae_encode on cuda1 (the 5080), 12:47:09: img2img, prepared pixels
  1x3x2304x1536 fp16 (20.25 MiB), tile 64, tile batch 2, answered memo<template+check and SERVED at 702.3 MiB (region
  663.97 + kept_to_end 22.4 + the plan's other terms 15.9); peak 706.6 MiB = region + kept 22.4 + input 20.2 --
  2,699,776 B over across 4 allocations, the overdraft's growth marked the region overdrawn and revoked its variant
  (`[plan-proof]`, correct). The same region ran 20 times in shadow on its pool figure (957.4 MiB, 16.6 MiB to spare)
  and the run itself was otherwise clean (matched 1,507, unplanned 0, conflicts 0). E37's new holds line read it
  exactly: 3 spans in 1 VA run, 0 retiring, 0 pending frees -- no granule slack; a planning term was missing.
  CAUSE: OffsetPlan::kept_to_end left out every INPUT site's to_end instances, on the rule "an input site's instances
  are the stage's inputs, funded as input_copy_bytes" -- but input_copy_bytes (Stage::resource_plans_for_inputs)
  counts only STAGE (bus) inputs. A host tensor that is no stage input -- fb::prepared_input / fb::arriving_input:
  SDXL's prepared pixels and inpaint masks, MOSS's and Anima's pictures and masks, H3's frames and references, the
  Qwen 3.5 and H3 text rows, the trainer's pictures -- is uploaded by the stage itself, so in a served plan it is in
  neither the region nor kept_to_end nor input_copy_bytes. The pool figure (shadow) holds it (the simulation counts
  every site), which is why only served runs could overdraw, and only where the plan's other terms were too small
  to absorb it (the 5080's tight tiled encode; the 5090's 4,341 MiB region of the same op had 108 MiB of other terms).
  FIX (61b72b5a): fb::meta_input marks an input CPU-prepared when its tensor is on the host and no stage boundary
  (PlanInputArrival) lists it -- the rule input_layout already used for the arrival layout, now one helper,
  PlanInputArrival::arrival_of; the mark is stored with the site (ProgramSite::prepared, the store's input flag
  0/1/2). kept_to_end counts a prepared site's to_end instances (ProgramSite::kept_own), so serve_proven funds
  them, and the arena files such an arrival in the Kept class, judged against kept_to_end as every kept instance
  is (E34), never the Input class, which stays the stage inputs' (input_copy_bytes). A stage input's site keeps
  the old rule. Considered and rejected: counting every input site in kept_to_end (double-funds each bus input,
  which input_copy_bytes already funds, and leaves the Input class unjudged); having each family declare its
  prepared uploads as input_copy_bytes, as the tagger seat does (a declaration at each of 35 call sites,
  that the trace already knows).
  AUDIT 1 (61b72b5a): no critical or high. FIXED (next commit): MEDIUM -- SDXL's pixel-ceiling probe passed its
  phantom hires latent (a host tensor) to the planner outside any stage boundary, so it read as CPU-prepared and
  raised kept_to_end by a latent: it now stands in a PlanInputArrival on the probed card, as the real stage's input
  does (Anima's and MOSS's probes build Meta tensors: no host input). LOW -- a CPU-prepared input whose site is NOT
  kept to the end, served by the pool (region refused, another stream, fenced, shadow) was filed Input, which no term
  holds: it is the stage's own program instance, so it is filed run-only and counted run-only, as every program
  instance the region does not serve is (the auditor's Kept would judge it against kept_to_end, which rightly lacks
  it); both paths (MakingRefused, the unserved branch) take the site's mark. NITs: meta_input asks the arrival once
  for the layout and the mark (input_layout's body is layout_arriving); the redundant `input &&`; the header's
  incident narrative trimmed to the rule. BY DESIGN, stated: meta_input's `like` must be the stage's own tensor
  (PlanInputArrival matches by identity; every caller passes it, the audit checked each) -- said in the header; an
  allocation outside an Input scope matched by size to an input site takes that site's class (a stage input's and a
  prepared input's sites of one aligned size could trade classes: the size-matching every site lives with).
  AUDIT 2 (7b2ffef7): no medium or high. FIXED: a retry's `arrived` was `input`, so a prepared input's pool-served
  program site was counted run-only on its first attempt but not on its retry (a plain program instance is counted on
  both, E38) -- an input's retry now counts as its class says (an arrival unless RunOnly; a non-input's never is); the
  retry and to_end comments, the `inputs` counter's and the unserved class's comments, and kept_to_end's (a prepared
  site not kept to the end is the region's, run-only when the pool serves it) now say so. CHECKED, no defect: a
  prepared upload allocates on the stage's current stream (transfer_prepared_tensor), so a routine run never takes the
  other-stream path that would carry its bytes into the residual proof; the probe's phantom keys the same layout as
  the real stage's input.
  AUDIT 3 (ef182a4e): no medium or high; two NITs (the retry rule's comment and this entry said it of every retry,
  true of an input's only) FIXED, comments only. E41's code is complete.
- [x] **E42** (CLOSED 12-24 01:1x) (FOUND 12-23 18:35, the P3 reading 19:2x) **a served h3_text_encode run held 5.09 MB past its plan
  while every class beside its region stayed within its declared term.** Job 35782924 (H3 image-to-video, vision,
  cuda0): stage-plan workspace 703.5 MiB (plan 738,197,504 B after granule rounding) = region 579.8 + declared kept
  100.2 + declared off-program 23.4. Run line: matched 4,165, run_only 15 with run_only_peak 0.0, kept_peak 100.2
  (= declared), off_program_peak 23.4 (= declared), input_peak 0.0, conflicts / unplanned / retries / other-stream /
  other-thread 0. The claim's overdraft line: the execution held 25 spans, 743,274,496 B (608,000,000 region;
  13,834,240 x2; 10,485,760 x7; 8,192,000 x3; 2,621,440 x3; 346,112 x2; 327,680 x3; 61,440; 10,240 x2; 8,192), the
  overdraft taken by a 13,834,240 B request (1351 tokens x 5120 x bf16: the LLM's states or embeds) with 8,757,248 B
  of plan left; finished 5,088,256 B over. ARITHMETIC: region + the kept and off-program peaks is at most 737.65 MB
  (and less when the two peaks fall apart in time), the claim held 743.27 MB: at least 5.6 MB held beside the region
  sat in no class's live figure. The three 8,192,000 B spans are exactly the off-program peak (24,576,000 B = 23.4375
  MiB); the other 110.7 MB stand against a kept term of 105.07 MB. CODE READ (cuda_arena.cpp note_pool_block): the
  kept, input and off-program classes are filed at the allocation's aligned ASK, the run-only class at the block's
  HELD bytes; the pool reuses a cached block up to 4x its ask (pool_block_serves), and a freed block stays held,
  cached, while the claim counts every span the pool holds. So a kept / input / off-program allocation that takes a
  larger cached block (the in-stage load's freed scratch, H3's load runs inside the stage's pool before the forward)
  holds bytes no declared term funds, and the plan's terms are live figures (measure_meta_load: a plain live peak,
  MetaAllocationTraceScope(512) without the graph pool) where the claim funds held ones. Only one served
  h3_text_encode run this build (3,215 served runs of every op, 0 others overdrawn): the slack is usually inside the
  granule rounding and the terms' non-coincident peaks. NEXT: the run's own trace (plan_trace_dir, on tmpfs -- the dev
  pool is 99% full) on an H3 vision job to name the unfiled spans before the fix is designed.
  PROVEN 12-23 19:22 (glucose, plan_trace_dir=/tmp/fb_trace_e42 for one boot, one H3 img2img vision job, 1024x1024,
  25 frames; trace off and restarted 19:24:50): the stage's run trace (5,232 allocations, 4,165 matched) replayed as a
  served run (matched to the region, the rest through the arena's best fit with pool_block_serves; scratch
  e42_replay.py): kept 91.44 MiB (= declared) and off-program 23.44 MiB (= declared) at their asks, but the pool
  CARVED 122.57 MiB. The load alone (its 1,050 off-program allocations, all freed): live peak 23.44 MiB, carved 31.88
  MiB -- three 2,621,440, three 327,680 and three 8,192,000 B blocks: the 8,192,000 B requests come after the smaller
  blocks are free and none fits them, so the small blocks stay cached, held, to the stage's end. They are exactly the
  2,621,440 and 327,680 B spans of the prod overdraft's holds line. CAUSE: the plan declares a load's scratch by its
  live peak (measure_meta_load: peak - live, a plain Meta trace) where the stage's execution pool is a caching pool
  that holds every block it carves until its release; and the arena filed the classes beside the region at their live
  asks, so the gap was no term's and only the claim's overdraft saw it.
  FIX (27a8139a, 19b1aba1): (1) measure_meta_load records the load's allocation order
  (MetaAllocationTraceScope::record_sequence) and replays its FREED allocations through the one caching simulation
  (PoolSimulation with the graph pool: best fit, pool_block_serves -- the arena's own rule, §5.3), the allocations
  still live at its end (the weights, which go to weight slots, never the stage's pool) left out:
  MetaLoadMeasure::held, and transient() is it. Every family's transient_load_bytes that comes from measure_meta_load
  (H3 text and attached LoRA, MOSS text and DiT, SDXL fp8 expansion, LTX, LTX VAE, text embedder, embedder kinds,
  background remover) is now the held figure. (2) The image family's FP8 text conversions, each a ResourceLiveness of
  its own and their max taken, are one ResourceLiveness(true) across every layer's tensors in the run's order (the
  layout is the module's registration order; each tensor's temporaries freed as the run frees them): conversion_held
  = its graph pool. (3) The arena files each class beside a region at the bytes of the blocks it made the pool CARVE,
  live or cached, never subtracted -- what the claim counts -- and a cached block is reused only by its carver's class
  where the plan funds the classes apart: off-program blocks only by off-program work in every region (the plan funds
  the load as its own pool and the program from an empty pool), every class only its own beside a SERVED region (each
  funded by its own term); a shadow region's program classes share their blocks as the plan's pool figure simulates.
  run_undeclared then judges exactly what is funded (kept carves = the kept asks, off-program carves = the load's
  simulated pool), and the residual (run-only) is the run-only blocks held, not their live peak.
  REJECTED: (a) a margin on transient_load_bytes -- a guessed size (no guessed sizes in admission); (b) releasing the
  load's cached blocks at its OffProgram scope's end -- the release waits for the stream's completion proof, so the
  blocks are still the claim's when the region is carved (the overlap stays, only shorter), and it costs every load
  driver unmaps and maps; (c) a joint simulation of load and program in one pool -- the plan's program trace is from
  an empty pool and its offsets are the region's, so the joint pool is not what either term funds; segregating the
  classes makes the run match the plan's model instead of the reverse; (d) exact-size reuse only beside the region --
  freed blocks of other sizes still stay held, the gap smaller but not gone.
  RESEARCH: PyTorch's CUDA caching allocator distinguishes memory_allocated (live tensors) from memory_reserved (live +
  cached blocks), and the gap between them is the fragmentation a caching pool holds
  (https://pytorch.org/docs/stable/_modules/torch/cuda/memory,
  https://discuss.pytorch.org/t/huge-gap-between-cuda-allocated-and-reserved-memories/156433); STAlloc
  (arXiv 2507.16274, 2025) measures and plans against reserved memory because an online best-fit allocator wastes up
  to 43% of it to fragmentation (https://arxiv.org/html/2507.16274v1); static planners place every tensor at a fixed
  offset in one arena and fund only what the plan places (arXiv 2203.00448) -- our region is that, and the pool beside
  it must be funded as reserved, which this fix does.
  AUDIT 1 (27a8139a + 19b1aba1), FIXED in 9f0cbbc6: CRITICAL the new sequence vector shared its name with the trace's
  structure hash (the build would fail) -- renamed `events`. DESIGN: "freed by the load's end" was the wrong test of
  the pool's -- a load frees weights too (an fp8 weight after its expansion, an INT8 weight's untransposed form after
  hold_int8_transposed), which the run frees from a weight slot, never the stage's pool; the arena routes by LIFETIME
  (Transient and Workspace to the execution pool, Weights to slots), and every load scopes its final weights Weights
  and its scratch Workspace or Transient (expand_fp8_to_dense, the LoRA reconstruction, qwen3's conversion, H3's
  scale transforms) -- so a load measure now runs under the loader's Weights lifetime (record_sequence opens it) and
  records only the Transient and Workspace allocations, live or freed, the same scopes as the run. MEDIUM SDXL's fp8
  expansions were a max of per-module measures -- one measure now; and the run packed the convolutions channels-last
  BEFORE expanding them (an expanded convolution stayed contiguous on a card without fp8 tensor cores, where the plan
  packed it after: a layout the trace never ran) -- the run now expands, then packs, and the plan measures expansion
  and pack as one load in that order; the pack's repack sum (resident alternative, and training's on top of the
  same measure: double) is gone with SdxlUnetPlanModel::repack_bytes. LOW an allocation's free is recorded only once
  the allocation is complete (`recorded`), never from an unwinding one; zero-byte allocations are not recorded; a
  failed class insert drops the base's stale entry, and a shadow carve drops it too. EXPLAINED: the kept class carves
  exactly its asks (a kept block is an instance kept to the stage's end; VmmSpace aligns a carve as the arena aligns
  an ask, 512); the residual is the run-only class's measure and a run proves its variant only with none. KEPT, said:
  text_embedder's INT8 "largest linear twice" is a shape-computed term for the held form's moment (in the loader's
  Weights scope, so not the pool's), conservative as workspace.
  (The FIX paragraph above says "FREED allocations": superseded by audit 1 -- the replay takes the Transient and
  Workspace allocations, live or freed, under the loader's Weights lifetime.)
  AUDIT 2 (9f0cbbc6), FIXED in df6ab8a4: MEDIUM several loads in ONE stage (SDXL training's two encoders beside the
  UNet, add_sdxl_clip_residency; Anima's text encoder, with_anima_text_encoder) took the larger of their load pools,
  but they share the stage's pool: a block one load leaves that no request of the next fits stays held, so their
  scratch can pass the larger, toward the sum. DESIGN: StageAllocationScope gives each outermost OffProgram scope a
  process-unique phase (ModelLoader opens one per whole load -- build, pour and finish; the MOSS merge nests inside
  its load's; the merged copy's publish is its own and allocates nothing on the card, D2H into pinned buffers), and
  the arena serves a cached off-program block only to its own phase: each load holds exactly the pool its own measure
  simulates, and a stage's loads ADD (both sites now sum; MOSS's text + DiT and merge sums were sums already). KEPT:
  job.cpp's text-embed merge takes the larger -- its forwards are one stage loading its model once. LOW the carve's
  unwind (after note_pool_block) now drops the block's class; record_sequence throws on a second call; the dead
  erase in the class insert's catch (operator[] throws only before inserting) is gone; the H3 attach comment (factor
  uploads are Weights, kept, counted as resident; the reconstruction is Workspace) and the INT8 comment say what
  each term funds. CHECKED, no defect: SDXL's promoted gate (the run) and the plan's weight_fp8 filter select the same
  layers (an int8-only representation has no weight_fp8 shells); the expanded convolution is already channels-last
  (Conv2dImpl::expand_fp8_to_dense allocates it so), so the pack after it is a no-op for it; every
  measure_meta_load load runs the run's own load code under the same Weights scope (ModelLoader::materialise).
  The rule since df6ab8a4: an off-program block serves only its own PHASE's work (not "off-program work").
  AUDIT 3 (df6ab8a4), FIXED in 14c9afca: MEDIUM text_embedder's INT8 held-form moment was maxed with the load pool,
  but the pool stays held beside it -- added now. LOW the SDXL encoders' sum is vacuous today (their plans declare no
  transient: a CLIP load is a plain restore, no pooled scratch) -- the sum stays, correct when one appears. LOW the
  MOSS merge -- E43 below. NITs: the phase restore commented. CHECKED: an off-program block is filed only on the
  stage's thread inside its scope (off_phase non-zero), other threads' allocations are run-only, never Off.
- [x] **E43** (CLOSED 12-23 23:1x, proven on glucose) (FOUND 12-23 20:0x, E42's audit 3) **the MOSS LoRA bake's merge scratch was the largest module's
  hand-computed working set, while every module's merge runs in one cached phase of the stage's pool.** merge_dit
  merges module after module on the card (load_dit, Transient, inside the DiT load's OffProgram phase); each
  module's fp32 rows and factors, freed, stay cached for the next module that fits them, and modules of other
  sizes grow the pool (the 11-26 measurement: 192, 192, 108 and 108 MiB cached side by side). The plan's
  device_bytes was max over modules of a formula (chunk x 24 + factors x 3 + ...) -- a guessed figure and the wrong
  shape (one module, not the pool). FIX (14c9afca): plan_moss_dit_weights replays merge_dit itself on the shape DiT
  in one load measure under the run's Transient scope -- the factors as planned (lora_factor_plan_meta_records: the
  plan's records as Meta tensors of their shapes and dtypes, in prepare_lora_factors' order) and the full-precision
  source by its headers (full_precision_rows' Meta path) -- and device_bytes is the pool it grows. To make the replay
  the run's allocation for allocation: merge_module's factor upload allocates on Meta (a Meta factor's .to(meta)
  allocated nothing; the run uploads each), and the full-precision LoRA factors' Meta path uploads as stored and
  then casts, as the run does (it made them at fp32 directly, one allocation short). MossBakeModule::device, its
  formula and full_precision_lora_device_bytes are gone (no reader). retire_merge_scratch still closes the merge's
  pool before the first forward, so the merge's pool and the sampling's never coexist.
  AUDIT 1 (14c9afca), FIXED in 6c84430a: HIGH the replay ran on the shape DiT, whose tensors are fp32, where the run
  binds the DiT file's dtypes (restore_module_from_host binds the source's): a bf16 dense weight's .to(fp32) and the
  cast back, run allocations, were no-ops in the replay -- every tensor of a merged module is now rebound, untraced,
  to a Meta tensor of its file entry's shape and dtype (file_key_for, as the master aliases it), a missing entry
  thrown. NIT the dead LoraFactorPlanModule::factor_fp32_bytes removed; comment and log ("merge_pool") say what it
  is. ANSWERED: the merge's library operators' workspaces (rotate_rows' matmul, addmm_) are the stage's workspace
  grant's (library_workspace_bytes), not the execution pool. NOTED: a LoRA stack that does not fit the full-precision
  source now fails in host planning (the same runtime_error), not at the run's merge -- earlier, before any card
  work. TO MEASURE: the replay's host cost on the planning path (about 170 modules x their chunks of Meta ops).
  AUDIT 2 (6c84430a), FIXED in c29c559e: MEDIUM (older than E43) the bake's host storage, destination_bytes, was
  read from the fp32 shape before the rebind -- a bf16 weight reserved twice over (a guessed size in effect); the
  rebind is now bind_file_layout, before the modules are listed. LOW a missing file tensor is a runtime_error (a
  data fault, as alias_master says it), and a shape the file holds otherwise is refused (alias_master's predicate).
  AUDIT 3 (c29c559e), FIXED in e319d6ab: the other three readers of moss_bake_modules (the baked-master lookups and
  load_dit's listing) still read the fp32 shape's destination -- moss_bake_modules now binds the file layout itself,
  so every caller reads the file's dtypes and the plan's modules are listed once; a W4 tensor is left to
  moss_bake_modules' own refusal; a missing entry and a mis-shaped one are said apart.
  AUDIT 4 (e319d6ab), FIXED in 7c76b9b8: no medium or high; a W4 module is skipped whole by bind_file_layout (its
  bias too, so its own refusal is always the one said); the replay's dependency on the shape moss_bake_modules bound
  is said at merge_dit's call. CHECKED: the run-time listing (load_dit) reads only cached headers, on the stage
  thread, under no other lock; the planning replay of load_dit never reaches it.
**DEPLOY 12-23 20:07:01 local: glucose on 7c76b9b8 (E42 after three audits + E43 after four), build id
ea10609ef6601d57, answering 20:07:08, 0 [error] lines. The store is cold (a new build id). To read at the next P3
readings: E42 on served regions (off-program and kept carves against their terms, 0 overdrawn), E43 on MOSS LoRA
bakes (the merge_pool figure, the merge's off-program carve against it, 0 overdrafts) and the replay's planning
cost.**
**P3 READING 12-23 21:1x (7c76b9b8, 1.1 h since 20:07, the store cold).** GET /plan: settle_checks 3,292,
differences 0, refusals 0, errors 0. 0 discards, 0 undeclared, 0 overdrawn, 0 plan-proof, 0 [plan] warnings, 0
[error] lines. E38: run_verify_answers 13, run_verified 12, misses 0. E39 answers: memo<trace 327, memo<template+verify
94, none 92, memo<template 28, memo<template+run-verify 12, memo<template+check 12. E43: 166 MOSS plans, every
bake already merged (merging=false, merge_pool 0) -- no merge yet to read. TWO DURABLE OVERDRAFTS, 21:09 and 21:12:
h3_dit_sample with a plain LoRA, 9,097,216 B past the durable plan each -- E44 (found, fixed below; not E42's: no H3
DiT stage with a LoRA appears in the logs back to 12-21, and E42 changed no durable path). R3 per run (first hour,
cold): moss_dit_sample 9.2%, moss_text_encode 8.3%, rrdb 4.2%, vae_decode 3.7%, vae_encode 2.4%; template share
moss_dit_sample 98%. Items 5 and 9 OPEN (cold store).
- [x] **E44** (CLOSED 12-24 01:1x) (FOUND 12-23 21:1x, this reading) **an H3 LoRA job uploaded the adaLN curve grid to the card whether
  or not an adaLN adapter took it.** Jobs 35785726 and 35785787: h3_dit_sample with a 208-module low-rank LoRA, 0
  adaLN adapters; durable plan 15,831,400,448 B, held 15,840,497,664 B (the DiT's slot 14,589,011,456, the factors,
  and one 11,020,800 B span). The 11 MB span is the curve grid: the pipeline (DiT recipe) uploaded it under the
  loader's Weights lifetime for every LoRA stack and passed it to apply_lora, which keeps it (adaln_curve_grid_)
  only on an adaLN hit; the plan counts it only when kept (h3_resource_plan, resident.add). Without a hit it sat in
  the weights band through the attach, no term's (11.02 MB less the durable plan's 0.88 MB of layout slack = the
  9.1-10.0 MB over). FIX (4b63ad0f): the pipeline passes the host grid; apply_lora uploads it, under the same Weights
  scope, only on the first adaLN hit (clear_loras resets it) -- the card holds it exactly when the plan counts it.
  REJECTED: counting the grid in the durable plan for every LoRA stack (funds 11 MB a stack without adaLN never
  uses); freeing it after the attach (the band still holds it through the factors' uploads).
  AUDIT 1 (4b63ad0f): no medium or high. CHECKED: apply_lora reads only the grid's definedness and width before its
  end (a host tensor serves); H3AdalnProj captures only its factors; the planner's Meta grid is kept as is, counted
  exactly when the run uploads it (same shape, fp32); a stack uploads once (the first adaLN hit), clear_loras resets
  it. NITs (b677e760, comments): the header states the grid's contract (host or card, uploaded once a stack only on
  an adaLN hit).
**DEPLOY 12-23 21:19:03 local: glucose on b677e760 (E44; the binary linked 21:18:30, after the comment-only
b677e760), build id 6197d4eee5329b97, answering 21:19:08. The store is cold again. To read: H3 LoRA stages' durable
peaks against their plan (0 overdrafts), and E42/E43 as before.**
- [ ] **E45** (FOUND 12-23 22:2x, prod monitor) **a stage's execution pool outgrows its workspace plan when another
  stage runs on the same card.** Five workspace overdrafts on glucose cuda0 22:07-22:18 (b677e760), none 21:19-22:07:
  sdxl_denoise_base 35787096 (+215,404,032 B), 35787179 (+79,151,616), 35787420 (+199,441,408); moss_text_encode
  35787297 (+66,010,624), 35787455 (+22,377,984). All shadow runs (served=false), each against the same plan its
  op's other runs met with room (sdxl 1024 base: plan 586 MiB, others peaked 434-547, these 776-791; moss text:
  plan 254-260, others 216-257, these 275-322). READING (since.log, 21:19-22:24, every sdxl_denoise_base and
  moss_text_encode run): solo on its card 0 of 144 overdrew; beside another stage on the same card 5 of 41 did --
  every overdraft is a concurrent run, and only cuda0 (the card that runs split lanes) had any concurrency. Not the
  load: 2 of 48 runs that filled their weights in-stage overdrew, 3 of 98 that did not. The holds line at each
  overdraft: 0 retiring spans, the card's pending frees 0.0 MiB at that moment -- the pool holds cached blocks it
  did not reuse, more than the simulation of the same program holds. A split lane runs on its own pool stream
  (lane.cpp); a block another stream touched is freed through stream events (deallocate_locked_), not straight to
  the cache, and a busier card retires those later; a block whose free is behind its events, or one that is
  `!ready` on another stream, or another class's (E42 block_serves), is passed by the reuse -- which of these is
  not yet known. STEP 1 (diagnostic, this commit): every execution-pool growth is counted with the states of the
  fitting blocks the reuse passed (fitting_block_state_locked_, the reuse's own tests in its order -- quarantined,
  retiring, pending-events, other-stream, uncached, other-class -- plus the pool's blocks still behind their stream
  events, which the reuse never sees), said at the pool's retirement as `[pool-refusals] ... growths=N/MiB past a
  fitting block: state=count/MiB`; [pool-growth]'s traced listing names the same states through the same helper
  (one classifier, not two). Then: read the overdrawn runs' refusals against their solo twins', and fix the cause.
  AUDIT 1 (7e701573): no critical or high. FIXED (this commit): a growth was counted before the carve -- a refused
  attempt the shim retries, or one the unlocked window abandons, counted again; now counted once the block is the
  pool's. The pending-events lookup walked the card's whole pending table on every growth; now skipped when it is
  empty and walked from the smaller side (this pool's blocks or the card's pending ones). A block of another class
  behind its events was named pending; the classifier now names the class first (a block that never serves this
  request whatever its events). The count can see only quarantined, other-class, other-stream (the cached blocks the
  reuse walked) and pending-events; live, retiring and uncached appear only in the traced listing -- said so in the
  header. `cached` (a block the reuse would have taken) is never counted. The line is said for every pool that grew
  (`none` when no growth passed a fitting block), so a solo run's none is read, not inferred. The redundant size test
  is gone.
  AUDIT 2 (2667d94f): no critical or high. FIXED (this commit): the count sat before the lane accounting's unwind (a
  failed lane_live_ insert returns the block, and the shim's retry counted it again) -- now counted after the last
  unwind, before the span is issued. The header named the countable states too narrowly (the count names whatever
  state a walked block is in; in practice the four above) and "class first" now reads: after the block's own
  unusable states (live, quarantined, retiring). The states are read before serve() drops the lock, said in the
  comment (a block readied meanwhile is still named: noise, not a defect). The line reads `growths=N/MiB, past a
  fitting block: ...` (states may sum past the growths: a growth passing several counts in each). The dead `cached`
  guard is gone; the pending walk and the traced listing share one lookup (holding_block). Kept: the line for every
  pool that grew (one ~150 B info line a stage, beside its [plan-offsets-run]).
  AUDIT 3 (3e91fa95): no critical, high or medium. FIXED (this commit): the count re-checks the pool's generation
  (safe today -- no unlock between the generation check and the count -- and kept safe against a later edit); a
  comment at the count says why `cached` is never set; holding_block's name and comment say it tests only the lower
  bound (each use applies the reuse rule's upper one), its ternary split out. KEPT: the header's "pending-events" is
  the printed name (kBlockRefusalNames), the enum's `pending`.
  AUDIT 4 (e9197cc9): no findings.
**DEPLOY 12-23 22:42:21 local: glucose on e9197cc9 (E45 step 1), build id ae22bd884b6a8744, MainPID 2317027,
answering 22:42:33. To read: [pool-refusals] for every concurrent cuda0 run that overdraws against its solo twins'
(E45 step 2), and E42/E43/E44 as before.**
- E45 READING 12-23 23:13 (30 min on ae22bd88, since45.log): 0 overdrafts, 0 undeclared, 0 [error]. 656
  [pool-refusals] lines. Of 59 sdxl_denoise_base / moss_text_encode runs beside another stage on cuda0, none overdrew
  (cold window before: 5 of 41). The only refusal state seen is other-class, and only in runs that filled their
  weights in-stage: 25-33 growths, 204-527 MiB, past the load's off-program blocks (E42's segregation, which the plan
  sums: those runs peaked 555 MiB against 596, their no-load twins 444). No other-stream and no pending-events yet.
  Many runs are served now (the store warm: 14 growths / 7.2 MiB beside a served region), and the cold-store shadow
  runs that overdrew are rarer. E45 stays open until an overdraft's refusals are read, or the next cold store (the
  next build) shows concurrent shadow runs within plan with the counts in hand.
**P3 READING 12-23 23:1x (glucose ae22bd884b6a8744 = e9197cc9, 0.5 h since the 22:42 deploy, store cold at boot;
p3c.py window from 04:42Z):** GET /plan settle_checks 2,450, differences 0, refusals 0, errors 0; run_verify 7
answers, 9 verified, 0 misses, 0 unsettled. since.log: 0 template discards, 0 undeclared, 0 overdrawn, 0
execution overdrafts (any kind), 0 plan-proof, 0 [error], 0 plan warnings; 363 served regions. Answers: trace 263,
template+check 265, template+verify 73, template 33, template+run-verify 9, none 124. Disk keys 795. E37: granule
slack peak 31.3 MiB, no overdraft to read. Every op 0 discards; R3/full/runs in the first hour of the cold store:
moss_dit_sample 17/32/122, moss_text_encode 15/31/133, moss_init_latent 9/13/187, moss_vae_decode 15/46/1041,
moss_hires_encode 0/22/88, ltx_* 2-8 R3 of 32-156, sdxl/rrdb/vae full traces 4-780 an hour as a cold store fills.
- E43 PROVEN ON GLUCOSE 12-23 23:1x: 96 MOSS bakes merged a LoRA (merging=true), merge_pool 154.3-174.5 MiB; every
  merging moss_dit_sample's off-program carve equals its declaration exactly (154.3/154.3, 172.1/172.1 x5,
  174.5/174.5 x4), undeclared 0, overdrawn 0, 0 overdrafts. [x] E43 closed.
- E44: no h3_dit_sample on glucose in this window; stays open to read.
- E42: 363 served regions, 0 overdrawn, 0 undeclared; stays open for one more cold-to-warm window.
- Items 5 and 9 (MOSS R3) stay OPEN: full traces still 31-46 an hour per MOSS op in a store 0.5 h old. P3 OPEN.
**P3 READING 12-24 01:1x (glucose ae22bd884b6a8744, 2.4 h since 22:42):** GET /plan settle_checks 8,861,
differences 0, refusals 0, errors 0; run_verify 98 answers, 69 verified, 0 misses, 0 unsettled. since.log: 0
template discards, 0 undeclared, 0 overdrawn, 0 plan-proof, 0 [error], 0 plan warnings, 836 served regions, ONE
execution overdraft (E46 below). Answers: trace 577, template+check 433, template 219, template+verify 217,
template+run-verify 69, none 288. Disk keys 1,438. E37 granule slack peak 48.3 MiB. Every op 0 discards. MOSS
R3/full/runs per hour (-2, -1, 0): moss_dit_sample 11/24/96, 42/60/364, 31/51/365; moss_text_encode 12/26/103,
26/46/464, 12/28/390; moss_init_latent 9/13/157, 0/50/529, 1/12/394; moss_vae_decode 15/46/841, 6/127/4651,
20/117/3085; moss_hires_encode 0 R3 of 22/69/62 full (its template share 0%: every run a trace -- to read why at
the next reading); ltx_* full traces 0-28 an hour. Items 5 and 9 stay OPEN (MOSS full traces 12-62 an hour, not
yet falling). E44: 50 h3_dit_sample lines, 0 durable overdrafts -- [x] E44 closed (its H3 LoRA stages within
plan). E42: 836 served, 0 overdrawn, 0 undeclared across cold-to-warm -- [x] E42 closed. E45: no overdraft of its
kind since 22:42 (pool-refusals: other-class only, in load runs); stays open. P3 OPEN.
- [ ] **E46** (FOUND 12-24 01:1x, this reading) **a template answer's program diverged from its run.** Job
  35790238's ltx_dit_sample (cuda1, answer memo<template, served=false, plan workspace 1,069,547,520 B) peaked
  1,166,908,928 B: 97,361,408 B over across 279 allocations. Its [pool-refusals]: 625 growths / 1,112.9 MiB, none
  past a fitting block -- NOT E45's kind: the pool reused every block it could, the program itself needed more than
  the template's. Its [plan-offsets-run]: skipped=186 conflicts=20 unplanned=8 retries=1 (every other run in the
  window: 0-1 skipped, 0-1 conflicts), first_conflict at sampler step 1/8, block 10/48, body 9 op 325 -- the run's
  instance lifetimes differ from the template's from there. It is the window's only run of its shape (output latent
  [1,16,128,17,17], 544x544) and the only ltx_dit_sample whose stream-decision said "stream" (run on cuda1 rather
  than wait for cuda0; the selected plan was the resident one, streamed=false, so not a streamed program). A plain
  template answer is unverified at its run (run-verify samples; settle checks later); this one was not settled
  before its run. TO DO: (1) find the template's source shape and why its program differs at block 10 of step 1
  (a mid-run path change is not shape-at-entry: a lazily made per-card or per-load resource, or a shape-dependent
  branch inside the block loop); (2) whichever it is, the fix makes the template's program the run's, or makes the
  template refuse that shape -- never a margin.
  (The watch on glucose's log missed this overdraft at 00:22: the monitor's last stage, `cut`, block-buffered into
  its pipe, so no line reached the watcher -- every E45 "silent" window 22:42-01:13 was blind. The readings above come
  from the log itself, not the watch; the watch now line-buffers every stage.)
  REPRODUCED 12-24 01:47 (glucose ae22bd88, plan_trace_dir=/tmp/fb_trace_e46 for one boot 01:46:58-01:48:37; the
  testset case e20_ltx_536x536x121 from fb_round42_ltxpads.jsonl, run through diag_e46.ini): the same shape TRACED
  (outcome=trace, "no variant yet" after the restart) plans ltx_dit_sample's workspace at 1,142.6 MiB, and its run
  matches that plan exactly (plan-offsets-run: skipped 0, conflicts 0, unplanned 0, overdrawn 0). The template that
  answered job 35790238 at 00:22 planned 1,019.6 MiB for the same width, height and frames: 123.0 MiB UNDER the
  full trace -- R4's one-sided rule broken by a template R3 had let answer alone (outcome=template, no entry, every
  symbol inside its verified range; the ltx_vae_decode beside it was sent to run-verify for "symbol input.0.3 outside
  its verified range", the DiT was not). The run had followed the template's program to step 1 block 10 and left it
  there (skipped 186, conflicts 20, unplanned 8): the program at 536x536 differs from the template's evaluation at
  536x536 mid-loop. This is one of R3's two stated remaining gaps (§"What remains, stated plainly": entries covered
  one by one, not in conjunction; or a formula right at every verified value and wrong between them), met on prod.
  The traces kept: /tmp/fb_trace_e46 (the 536 run trace, 161 MB; the run traces of the other stages). The plan
  trace of the 536 DiT was not written to that directory (only ltx_text_encode's were): why, to find.
  NEXT: (a) evaluate the template that answered at 00:22 at the 536 binding and diff its allocation sequence against
  the 536 run trace, site by site -- plan_eval_bench evaluates only at verified bindings, so it gains a binding
  argument and a sequence dump; (b) name the rule (an operator shape rule wrong between tested shapes, or a
  conjunction of entries never verified together), fix it at its source (§6's rule, or R3's signature carrying the
  conjunction); (c) add the shape to §12's differential test.
  CORRECTION 12-24 01:5x: that repro was text-to-video, a different program. The store's ltx_dit_sample key holds
  variant 1 (42 guards; lh verified {14,16,19,20,21,23}, lw {13,14,15,16,19,22}, lt {16}) and variant 2 (lt 31);
  the t2v trace made a 34-guard variant: variant 1's 8 extra guards are the image-conditioning path (aten::narrow
  of the first frame's lh*lw tokens, the branch at foxburrowd+0x10ca0f7: min(lh*lw, lt*lh*lw) < lt*lh*lw). Job
  35790238 was image-to-video: variant 1 at lh=lw=17, inside both verified ranges, no entry, so R3 let it answer
  alone. REPRODUCED AS I2V 01:51 (img2img 536x536x121, 8 steps, trace boot 01:50:56-01:51:48, /tmp/fb_trace_e46i):
  the full trace plans workspace 1,159.4 MiB; its run matched it (skipped 0, conflicts 0, unplanned 0), region 583.3
  MiB and 174,465 matched allocations -- the prod run's region was 583.3 MiB with 174,243 matched, the same program.
  Variant 1's answer, 1,019.6 MiB, is 139.8 MiB UNDER the full trace at a binding inside its verified range: R3's gap
  (2) (or (1)) met. The plan trace of the correct program is kept: /tmp/fb_trace_e46i/testset-f04cf618...#8.
  ltx_dit_sample.cuda0.trace. NEXT (a) unchanged: plan_eval_bench evaluates variant 1 at lt=16 lh=17 lw=17 and dumps
  its allocation sequence for diff.py against that trace.
  TOOL (fbc12750): plan_eval_bench --diagnose A.key:i B.key:j evaluates variant i of A at variant j of B's verified
  binding beside B, every pass replayed and recorded, and prints R4's own replay diagnosis (diagnose_replays). KEYS:
  the prod job's key (k/20504150..., stream_gated 1; its twin 7568e57c, stream_gated 0) has scheduler_ltxv=1,
  schedule_branches nnnnnn00; the 01:51 repro's (c5225952..., twin 117af127) scheduler_ltxv=0, nnnnnnn0 (the job
  field "scheduler": "ltxv" selects it; the repro set lacked it). DIAGNOSIS (variant 1 of 20504150 at the repro's
  binding input.0.1=1024 lt=16 lh=17 lw=17 audio=127, against the repro's traced variant): the two replays agree
  allocation for allocation through allocation 160,119 of 183,000; the first difference, at 160,120 (87.5% = the
  8-step schedule's 7th step, where the two keys' schedules branch differently), is the scheduler's, not R3's. So
  VARIANT 1'S PROGRAM AT 17x17 IS THE TRACED PROGRAM, size for size, through step 1 block 10 and to step 7: the prod
  run that left the program at step 1 block 10 (skipped 186, conflicts 20, unplanned 8) left a program the template
  had right. The divergence is the RUN's (as E45's runs grew past a plan that was right), and the 139.8 MiB is not a
  wrong formula: the bench's stand-in workspaces are equal on both sides (2,620.6 MiB each), so the figure's gap
  lies in what the bench cannot see -- the real library uses prepared at the daemon's evaluation (their workspaces
  and kernel choices at 17x17) or the run's own departure. NEXT: (a) the daemon's evaluation of variant 1 at 17x17
  with real operators against the trace's uses (UseWork, diagnose_use_work) -- a check-mode evaluation on glucose;
  (b) the run's departure at step 1 block 10: what makes a run of this program allocate differently mid-loop
  (job 35790238 ran on cuda1 after a "stream" verdict -- the 5080 shared; E45's concurrency, here with the
  program's own order changed: conflicts, not only growths).
  TOOL AUDIT 1 (fbc12750): no high. FIXED (this commit): the diagnosis now settles as the daemon's check does
  (--unsettled replays every pass; the earlier reading was unsettled); the mode runs inside one try (a missing file,
  a throwing evaluation: said, exit 1, no terminate); the variant argument is parsed strictly (from_chars, 1 and up,
  no trailing text) and a lone --diagnose, or other files and modes beside it, is a usage error; the allocation count
  is said once a side, each draft's figures by its index; a stand-in ambiguity is tested per side (B alone, then A
  beside B) and only for stand-in kinds; the normal path and --diagnose share verified_binding. SETTLED READING: the
  same -- 33,207 allocations against 33,222, first difference at 29,182 (the last step's region, the schedulers'),
  everything before it equal.
  TOOL AUDIT 2 (ec8ffef6): no medium or high. FIXED (this commit): a second --diagnose pair, and the timing options
  (--repeat, --flush, --idle) beside --diagnose, are usage errors, as is --unsettled without it; the stand-in check
  runs A alone, B alone, then both (each message names which); <charconv> in order. Same reading after the rebuild.
  TOOL AUDIT 3 (6b530d9f): one NIT (the header's usage line lacked --unsettled), fixed dab683d7. The tool is done.
  READING 12-24 02:0x (three img2img ltxv 536x536x121 testset jobs, 02:04:16-02:04:48, no trace boot; a prod job of
  the same shape had made the memo at 01:58:57, variant 1/2, so all were memo hits and no R4 check ran): variant 1's
  answer at 536x536 IS PER CARD -- cuda0 workspace 1,147.4 MiB (first testset job; peak 1,019 MiB; the next two
  served regions, 712.5 / 584), cuda1 1,019.6 MiB (prod 35792905 at 02:04:32 peaked 955; 35792669 at 01:59 planned
  1,031.6 peaked 967). All four runs of the variant here matched it exactly (plan-offsets-run: matched 174,450,
  skipped 0, conflicts 0). So: the 00:22 run (cuda1, plan 1,019.6) is the ONLY one of six runs of this variant at
  this shape that left the program; the same plan on the same card held its run at 955-967. The 1,019.6 against the
  trace's 1,159.4 is the card's (the trace was made on cuda0; the template's per-card evaluation prepares the real
  library uses for the card it plans), not a wrong formula: the earlier "139.8 MiB under" compared a cuda1 answer
  with a cuda0 trace -- WITHDRAWN. What remains of E46 is the 00:22 run's departure: one run, on cuda1 after a
  "stream" verdict (cuda0 busy, the job ran beside other work), left a right program at step 1 block 10 with 186
  skipped, 20 conflicts and 8 unplanned allocations, and grew 97 MB past it. Same shape as E45 (a run that departs
  from a right plan under concurrency), with the program's order changed, not only its blocks' reuse. NEXT: E45 and
  E46 are one question -- what in a concurrent run changes its allocations -- read together at the next occurrence
  (both now carry [pool-refusals]; the offsets line names the first conflict's site and op).
**P3 READING 12-24 03:1x (glucose ae22bd884b6a8744, 1.2 h since the 01:51:42 restart -- three restarts for E46's
repro, the store kept on disk; p3c.py window from 07:51Z):** GET /plan settle_checks 2,462, differences 0,
refusals 0, errors 0; run_verify 73 answers, 49 verified, 0 misses, 0 unsettled. since.log: 0 template discards, 0
undeclared, 0 overdrawn, 0 execution overdrafts (any kind), 0 plan-proof, 0 [error], 0 plan warnings; 339 served
regions; 15 h3_dit_sample lines. Answers: template 325, template+check 141, template+run-verify 49, template+verify
43, trace 65, none 138. Disk keys 1,567. [pool-refusals]: 636 none, 12 other-class, no other state. MOSS this hour
(R3/full/runs): moss_dit_sample 16/20/483 (was 31/51/365 at 01:1x), moss_text_encode 8/16/499 (12/28/390),
moss_init_latent 0/6/488 (1/12/394), moss_vae_decode 1/58/3824 (20/117/3085), moss_hires_encode 0/0/72 with its
template share now 100% (0% at 01:1x: its first hour's every run was a trace). Every op 0 discards. Items 5 and 9:
full traces falling as R3's coverage fills (moss_dit_sample 4% of runs, text 3%, init 1%, vae 1.5%), not yet
settled -- OPEN, read again next hour. E45/E46 open (no occurrence since 00:22). P3 OPEN.
**P3 READING 12-24 05:1x (glucose ae22bd88, 3.2 h since 01:51):** GET /plan settle_checks 5,364, differences 0,
refusals 0, errors 0; run_verify 117 answers, 70 verified, 0 misses, 0 unsettled. since.log: 0 template discards,
0 undeclared, 0 overdrawn, 0 execution overdrafts, 0 plan-proof, 0 [error], 0 plan warnings; 779 served regions.
Answers: template 514, template+check 351, template+run-verify 70, template+verify 86, trace 160, none 277. Disk
keys 1,749. [pool-refusals] 1,197 none, 21 other-class. MOSS R3/full/runs per hour (-2, -1, 0 partial):
moss_dit_sample 16/20/467, 18/38/726, 9/11/74; moss_text_encode 8/15/482, 18/29/733, 8/9/75; moss_init_latent
0/6/472, 3/19/726, 0/1/77; moss_vae_decode 1/53/3677, 12/151/6249, 12/22/528; moss_hires_encode 0/0/72, 0/58/322,
0/0/0; moss_ref_encode0 12/14/112, 12/14/56. Every op 0 discards. Items 5 and 9 OPEN: the 04:xx hour's traffic
(726 dit runs) brought new keys -- not settled yet.
- [x] **E47** (CLOSED 12-24 07:1x, proven on glucose) (FOUND 12-24 05:1x, this reading) **moss_hires_encode's keys split by the input's memory layout.**
  The hour's 58 hires-encode traces were all "no variant yet" -- new keys, 18 a job (9 tile/batch choices x 2
  cards, the plan building every alternative), the same 2000x1296 shape traced again one minute later (03:23:14,
  03:24:14). The two jobs' keys differ only in input.0's layout: one contiguous (input.0.contiguous=1), the other
  a channels-last view (contiguous=0; chain 2,3,1; the NHWC stride pattern) -- the upscaled picture handed over by
  its producer (the RRDB upscaler runs channels-last; the other producer hands NCHW). stage_hires_encode makes it
  contiguous itself (`upscaled.to(device, kFloat32).contiguous()`, moss_pipeline.cpp:2368), so the two programs
  differ by that one copy, and the key, rightly, tells them apart: correct, never wrong -- but every MOSS hires
  shape needs R3's coverage twice, 18 more full traces a new shape. TO DECIDE (research first, per the owner's
  rule): a canonical layout at the stage boundary (the producer publishes its output NCHW-contiguous, its plan
  counting the copy it then makes, the consumer's program one), or the consumer's key folding the layout (the
  copy a guarded branch of one template, R3 covering it as an entry). The first removes the split for every
  consumer of a channels-last producer (the same split can exist for ANY stage fed by RRDB: to sweep).
  FOUND THE SOURCE: both MOSS hires paths take the picture from one producer, MossEsrganStage ->
  run_upscale_picture -> upscale_picture (esrgan_common.cpp), which runs the RRDB channels-last
  (UpscaleIo::channels_last) and hands its output on as it is when the target is the net's exact scale, but through
  a bicubic resize (fb::interpolate, NCHW out) when it is not: the layout follows the asked size. The same holds for
  the Bytes handoff (unit_to_bytes keeps its input's layout: SDXL hires and the standalone upscale) -- every
  consumer of an upscale was split. DECIDED: the canonical layout at the handoff, at the producer. A tensor's memory
  format propagates through elementwise ops and is the producer's business (PyTorch's channels-last tutorial,
  https://pytorch.org/tutorials/intermediate/memory_format_tutorial.html, describes the format preserved by
  operators and converted explicitly where a model wants it), and the consumer's key then names one program. The second way (one template with the copy as a guarded branch) keeps two programs alive and R3 still
  covering both arms: rejected. Cost: the same one copy, made once in the producer (contiguous() is the tensor
  itself when it already is, so the resized path is unchanged), the consumer's own copy then a no-op; for Bytes
  the layout is set inside the uint8 conversion's own kernel (Tensor::to with MemoryFormat::Contiguous), no extra
  copy. FIX (this commit): upscale_picture's Signed output `up.contiguous().mul_(2).sub_(1)`; unit_to_bytes and
  signed_to_bytes convert to uint8 NCHW-contiguous (one rule for every bytes handoff); the headers say so. The
  upscale stage's plan traces this same body, so its plan counts the copy. To read after the deploy: MOSS, Anima
  and SDXL hires-encode keys with input.0.contiguous=1 only, and moss_hires_encode needing one key set per new
  shape (18 full traces: 9 tile/batch choices on each of 2 cards), not two (36).
  AUDIT 1 (e3ea4e41): no critical or high. FIXED (this commit): `up.contiguous().mul_()` kept the channels-last
  original alive through the scaling and to the function's end; now `up = up.contiguous()` releases it right after
  its copy (the copy's own instant holds both, as any copy does).
  The net's channels-last output comes only from the untiled forward (the tiled
  canvas is NCHW; realesrgan.cpp), said in the comment. unit_to_bytes and signed_to_bytes are restored to keep
  their input's layout: made dense there, every channels-last VAE decode's final host pack (pack_rgb_bytes'
  permute, free on a channels-last uint8 source) paid a host copy of 3*H*W bytes; the rule is the upscale
  handoff's alone -- its Bytes output is made dense after the uint8 cast (the quarter-size copy, only when the net
  ran untiled). TO CONFIRM after the deploy (audit's PLAUSIBLE): the Meta trace sees the same copy as the run (the
  contiguous rule judges the Meta tensor's own layout; Meta conv output follows its input's format) -- read the
  upscale stages' plans against their runs, 0 overdrafts.
  AUDIT 2 (50e8bae2): no high. FIXED (comments and this text): the bicubic resize keeps its input's format, so an
  untiled channels-last output stays channels-last through the resize and is copied at the handoff too (the code
  copies on every such path; only the comment was wrong); the release shortens the two pictures' overlap, it does
  not lower the copy's own peak. esrgan_common.cpp:82, 121 columns since 12-19, wrapped.
  AUDIT 3 (212b9dd1): no code finding; two NITs fixed (449b7744: the comment names each output's release -- Signed
  right after its copy, Bytes' float original to the function's end; one design line rewrapped).
**DEPLOY 12-24 05:22:33 local: glucose on 50e8bae2's code (E47; the comment-only 212b9dd1/449b7744 after it change
no behaviour), build id 630d09c32f69425d, MainPID 3101706, answering 05:22:45. The store is cold. To read: hires
encode keys with input.0.contiguous=1 only (MOSS, Anima, SDXL), the upscale stages' plans against their runs (0
overdrafts), moss_hires_encode one key set a new shape; and E45/E46 in a cold store's concurrent shadow runs.**
**P3 READING 12-24 07:1x (glucose 630d09c32f69425d = E47, 1.7 h since the 05:22 deploy, store cold at boot; p3c.py
window from 11:22Z):** GET /plan settle_checks 7,641, differences 0, refusals 0, errors 0; run_verify 77 answers, 47
verified, 0 misses, 0 unsettled. since.log: 0 template discards, 0 undeclared, 0 overdrawn, 0 execution overdrafts
(any kind), 0 plan-proof, 0 [error], 0 plan warnings; 299 served regions. Answers: trace 268, template+check 143,
template 134, template+verify 106, template+run-verify 47, none 145. Disk keys 773. [pool-refusals] 695 none, 21
other-class. MOSS R3/full/runs this hour (a cold store's first full hour): moss_dit_sample 71/102/771,
moss_text_encode 35/56/773, moss_init_latent 0/13/786, moss_vae_decode 0/145/8816, moss_hires_encode 0/22/605.
Every op 0 discards. Items 5 and 9 OPEN (a cold store fills again). E45/E46: no occurrence in a cold store's
concurrent first hours either; open.
- E47 PROVEN ON GLUCOSE 12-24 07:1x: the store's 44 hires-encode keys (MOSS, Anima, SDXL) all carry
  input.0.contiguous=1 -- none channels-last; moss_hires_encode's two new shapes this window (1536x2048,
  2048x2048) were each traced once, 22 plan lines a shape (its tile/batch choices on both cards), no shape traced
  twice as 2000x1296 was at 03:23/03:24; the upscale stages ran with 0 overdrafts (the plan counts the handoff's
  copy). [x] E47 closed.
**P3 READING 12-24 09:1x (glucose 630d09c3, 3.7 h since 05:22):** GET /plan settle_checks 16,105, differences 0,
refusals 0, errors 0; run_verify 187 answers, 107 verified, 0 misses, 0 unsettled. since.log: 0 template discards,
0 undeclared, 0 overdrawn, 0 execution overdrafts, 0 plan-proof, 0 [error], 0 plan warnings; 1,095 served
regions. Answers: trace 826, template+check 468, template 429, template+verify 318, template+run-verify 107, book 1
(a PlanBook answer under PlanNoTraceScope: a worker's build had asked that exact key -- plan_cache.cpp unbuilt(),
by design), none 504. Disk keys 1,602. [pool-refusals] 2,095 none, 113 other-class. MOSS R3/full/runs per hour (-2,
-1, 0 partial): moss_dit_sample 71/100/763, 52/105/599, 43/60/497; moss_text_encode 35/56/765, 33/65/592,
22/34/483; moss_init_latent 0/13/778, 40/156/1384, 1/7/949; moss_vae_decode 0/145/8564, 75/224/8486, 4/50/4429;
moss_hires_encode 0/22/517, 0/29/1964, 0/11/616. Every op 0 discards. Items 5 and 9 OPEN: the cold store's full
traces fall more slowly at daytime traffic (moss_dit_sample ~9% of runs for three hours: prod's MOSS shapes keep
arriving new); read again. E45/E46: none in 3.7 h of a cold store; open.
**P3 READING 12-24 11:1x (glucose 630d09c3, 5.7 h since 05:22):** GET /plan settle_checks 22,150, differences 0,
refusals 0, errors 0; run_verify 372 answers, 219 verified, 0 misses, 0 unsettled. since.log: 0 template discards,
0 undeclared, 0 overdrawn, 0 execution overdrafts, 0 plan-proof, 0 [error], 0 plan warnings; 2,246 served
regions. Answers: trace 1,221, template+check 1,205, template 954, template+verify 443, template+run-verify 221,
book 1, none 995. Disk keys 1,947. [pool-refusals] 3,949 none, 209 other-class. MOSS R3/full/runs per hour (-2, -1,
0 partial): moss_dit_sample 40/53/460, 27/47/516, 23/40/805 (11.5%, 9.1%, 5.0% of runs); moss_text_encode
19/28/444, 17/33/518, 1/18/761; moss_init_latent 1/7/912, 0/8/670, 0/30/1065; moss_vae_decode 4/43/4139,
0/71/5049, 12/135/7286; moss_ref_encode0 0/14/252 (new shapes). Every op 0 discards. Items 5 and 9 OPEN: full
traces falling (dit 11.5% -> 5%, text 6% -> 2%) while new shapes keep arriving at daytime volume; read again.
E45/E46: none in 5.7 h; open.
- [ ] **E48** (FOUND 12-24 12:23, prod monitor) **a refused weight-slot commit leaves its slot held while the load
  goes per-tensor: the model's weights held twice.** Job 35805443's embed stage (gemma4-vision, cuda0, a cold load;
  template answer, durable plan 1,140,850,688 B) peaked at 2,278,297,600 B durable: 1,137,446,912 B over, across 353
  allocations. Sequence (glucose log 12:22:59.893-12:23:08.256): placement cold on lane 2; reserve-evict of
  LTX-VAE (1,384 MiB) to make room; `[weight-fill] dev=0 'gemma4-vision...' commit refused -- per-tensor band
  fallback (displaced '-')` (module_load.hpp begin_weight_fill: plan_fill gave a plan, commit_fill returned false);
  the first overdraft at once (kind=durable, asked 47,185,920 B with 1,696,768 B of plan left), the stage holding a
  1,139,148,800 B gemma4-vision span (the slot plan_fill carved for the fill, Arena::plan_fill's new-slot path:
  space_.alloc(durable, tenant)) beside the per-tensor fallback's first tensor; the load then restored 1,086.3 MiB
  per-tensor in 6,808 ms at 0.18 GB/s (H2D 6,192 ms; the same model's slot load on cuda1 at 12:19:01 took 156 ms
  at 7.5 GB/s). ONE stage, one load (no peer lane on the tenant: one LOAD_EMBED line). [pool-refusals] none (not
  E45's kind: a durable overdraft, the execution pool within its plan). THREE DEFECTS: (1) commit_fill refuses
  without a reason -- six silent refusal paths (no slot at the plan's base; generation, tenant, pins or
  fresh_unpinned changed; adopt_span refused) of which only two log -- a silent fallback, against the standing
  rule; (2) the refused plan's freshly carved slot stays held (and charged to the stage) while the per-tensor load
  allocates the model again: twice the weights; (3) the per-tensor fallback ran at 0.18 GB/s, ~40x slower than the
  slot. FIX DIRECTION (to research and decide): commit_fill names its refusal; a refused plan gives back a slot
  it carved (its span vacated, not charged), so the fallback holds one copy; and why this commit was refused at
  all (a lone filler on a slot it just carved should not be refusable), then why the fallback's H2D is that slow.
  WATCH NOTE: the log watch missed this overdraft too: its truncating stage (`stdbuf -oL cut`) never flushed in
  this environment (tested 12-24 12:5x: tail|grep delivers, the stdbuf cut stage delivers nothing) -- every watch
  window since 01:13 was blind; the readings came from the log itself. The watch now truncates with a second
  `grep --line-buffered -o`, tested, and also flags `commit refused`.
  STEP 1 (this commit): commit_fill names every refusal (seven paths: abandoned, no tenant, no slot at the base,
  a peer mid-fill, generation moved, occupant changed, pinned, fresh-unpinned, vacated-unreclaimable, adopt
  refused) through an optional out-parameter; both callers (module_load.hpp's layout fill and begin_weight_fill)
  say it, and on refusal run a soft reap first (reap_free_slots: every unoccupied, unpinned slot not mid-fill is
  vacated, its VA kept for a zero-call reclaim -- the plan's own unfilled slot among them), so the band path's copy
  is the only one held. REJECTED: a one-slot vacate helper factored out of reap_free_slots_locked_ (its fence and
  vacancy accounting are the delicate part of the file; a refusal is rare, and the reap vacates only slots nobody
  holds, which the next pressure would vacate anyway). NEXT: the reason of the next refusal names the cause; then
  the cause's fix, and the fallback's 0.18 GB/s.
  AUDIT 1 (a2105c14): no critical or high; two medium, both against the broad reap. (a) The reap vacates every
  unoccupied slot, a peer's planned-but-uncommitted slot among them, and its vacate is FENCED (lane streams exist),
  so that peer's commit then refuses ("vacated in the gap, not yet reclaimable") -- a refusal cascade; (b) a fenced
  vacate refunds the durable charge only at a later fence sweep (vmm_space idle_span: refund only when unfenced),
  which the callers never ran -- the double hold could outlast the band walk. FIXED (this commit), by the targeted
  release the audit names: FillPlan::claimed (plan_fill sets it when it carved a slot, recarved one from vacancies,
  or reclaimed a vacancy -- funded by this plan, never read since) and Arena::release_unfilled_plan, which vacates
  that one slot, unfenced (nothing can be reading bytes no fill wrote), when it is still unoccupied, unpinned and
  not mid-fill: the charge refunded at once, no peer touched. The earlier rejection of a one-slot helper is
  withdrawn: it was the precise fix. Also: the vacate is hoisted out of the log call (no side effect in a format
  argument); the line says the plan's slot "vacated, N MiB" or "kept: <why>", never an ambiguous 0; and
  begin_weight_fill's declined-eviction path, silent before, now says it.
  AUDIT 2 (97c0ef43): no high; one medium. FIXED (this commit): release_unfilled_plan checked the slot by key and
  base only -- a peer could take the funded slot in the plan/commit gap, fill it, run, release it (generation
  bumped, kernels maybe still queued), and the refused plan would then vacate it unfenced: the context-death class
  the vacate fence exists for; now the slot's generation must equal the plan's (a reclaim keeps it; a fill, a
  release or a recarve moves it). The release takes reap's CaptureSensitiveClaim. Said plainly in the header: a
  free slot the plan took without funding it (unoccupied, mapped, not vacant: it may have been read) is not
  released here -- the fenced reap vacates it under pressure -- so the fix covers the funded case, which is the
  12:23 one (a fresh carve); and the refund can wait for a fence sweep when a wider fenced guard covers the base
  (rare, bounded by the sweep). cuda_arena.hpp:1354 (126 columns since 09-17) wrapped.
  AUDIT 3 (02ebac3f): no finding above NIT (the claim before mu_ is no inversion: CaptureSensitiveClaim never
  blocks; the generation check exact -- only begin_fill, release and rename mint one, a reclaim keeps it). NIT
  fixed: a capture refusal's reason says the vacate is deferred to a later reap (in the next build; a log string).
- [ ] **E49** (FOUND 12-24 13:0x, the watch's first live events) **three served-plan proofs failed on glucose
  630d09c3 (cuda0, the 5090), each caught and self-corrected by the system, each a defect by P3's rule.**
  (1) 11:37:32 h3_image_encode, job 35804278 (a cold load of tenErosMaxCompact, a served region of 686.1 MiB):
  plan-offsets-run overdrawn=1 -- run_only_peak 1.7 MiB carved by run-only instances beside the served region
  (run_only=6, to_end=6 with one input), kept 0.6 against declared 0.6 -- and `[plan-proof] ... its variant is
  revoked (shadow, on the pool figure, for the rest of the build)`. (2) 12:57:29 moss_vae_decode tile 48 batch 2
  (job 35806539, answer template+run-verify, served): undeclared=1, kept_peak 51.5 MiB against declared 51.0, and
  `[plan-proof] ... a run's program left the plan of the answer R3's gap was left to (bindings |67,120,): the
  variant's gaps are traced from here` -- GET /plan run_verify_misses 1 (the build's first, of 552 run-verify
  answers) -- and the variant revoked. (3) 12:58:08 moss_vae_decode, the same key: undeclared=1, kept_peak 52.0
  against declared 51.4, revoked. 484 served runs of this representation since 05:22; these are its only two.
  Both moss runs carved ~0.5 MiB more in the KEPT class (the stage's outputs kept to its end) than the plan's term;
  the h3 run carved run-only instances the served region did not hold. Not E45/E46 (no growth past a fitting
  block; [pool-refusals] none), not E48. TO DO: (a) the moss miss at latent 67x120: which kept instance is bigger in
  the run than in the template's evaluation (a size formula wrong between verified values -- R3's stated gap (2) --
  or a run departure as E46's), read from a run trace of that binding beside its template (plan_eval_bench
  --diagnose against a trace at 67x120); (b) the h3 image-encode overdraft: which allocations were run-only beside
  the served region (the offsets line's first_conflict / unplanned fields, a run trace of the shape).
  (b) READ 12-24 16:3x over the day's 73 h3_image_encode runs: 71 shadow runs, run_only=6 with to_end=6 and
  to_end_inputs=1, run_only_peak 0.0 (a shadow region shares its program's freed blocks); the ONLY two served runs
  (11:37:32 and one more, regions 686.1 / 674.5 MiB) carved those same six run-only instances at 1.7 MiB as their own
  class, which no term holds -> overdrawn, revoked. So the six instances are the same in both; serving exposes their
  bytes. Five are the program's instances kept to the end (declared_kept 0.6 MiB covers kept-class ones), the sixth
  the CPU-prepared keyframe's program site, which E41 counts run-only beside its input arrival (to_end_inputs=1).
  The proof (region_verdict: run_only == to_end - to_end_inputs, i.e. 6 == 5) should refuse such a run as a miss --
  that both runs were SERVED says the variant was proven on other runs, so this binding's run differs from the
  proving runs by that one instance. NEXT: read the proving runs' counts for this key (record_kept_run's proof per
  variant) and make the prepared input's program site a declared term (E41's kept) or never served -- after a
  repro of an H3 img2img vision job served on glucose (the keyframe path).
  (b) READ 2, 12-24 17:3x, the 11:37:32 served line in full: matched 354, to_end 6, to_end_inputs 1, run_only 6,
  run_only_peak 1.7 MiB, kept_peak 0.6 = declared 0.6, INPUTS 2, conflicts / unplanned / other_stream / fenced /
  region_refused / retries 0. The verdict's own arithmetic (run_only == to_end - to_end_inputs: 6 vs 5) misses, so
  one instance beyond the five non-input to_end ones went to the pool -- and with no conflict, fence, stream or
  refusal on the line, the serve branch would have served any matched program instance, so the sixth is an
  allocation the cursor did NOT match as a program instance yet counted run-only: the second input arrival is the
  candidate (inputs 2, to_end_inputs 1). The counts cannot name it. CAPTURE (17:3x): conf plan_trace_dir =
  /tmp/fb_traces_e49 (tmpfs), glucose restarted, six identical H3 keyframe jobs (tenErosMaxCompact_v10 img2img
  704x416x49, LCM 8 steps; scratchpad e46/fb_e49.jsonl) so the variant proves and a run is served; the served run's
  .run.trace beside its plan trace names the allocation. (The restart starts P3's window again; E49(b)'s fix needs
  a deploy regardless.)
  (b) CAUSE FOUND 12-24 17:3x (capture, 6 shadow runs at 704x416, each run_only 6 / to_end_inputs 1 as prod's; the
  run trace of #4, resolved by run_trace_callers.py): 354 of 361 allocations matched program sites; the seven not
  matched are the six 110,080 B instances kept to the end and ONE transient, allocation #10, aten::empty of
  1,757,184 B, freed at once -- the 1.7 MiB of the served runs' run_only_peak. Its size is the keyframe exactly
  (3 x 416 x 704 x fp16), made right after the VAE encoder's conv_in reflect pad of it (1,771,008 B = 3 x 418 x 706
  x 2). CUDA's reflection_pad3d makes a non-contiguous input contiguous inside the kernel (its Meta kernel makes no
  such copy), and the keyframe IS non-contiguous: H3's host preparation (`normalised`, minimax_h3_pipeline.cpp)
  returned hwc.permute({2,0,1}).to(float) -- .to keeps a permuted view's strides -- and fb::arriving_input uploads
  it with them (fb::meta_input rebuilds those same strides for the plan, faithfully: the plan's tensors are right;
  the kernel's internal copy is what no trace sees). A shadow run reuses a freed block for the copy (peak 0); a
  served run carves it as run-only -> overdrawn. FIX (this commit): the host preparation converts to float in the
  CONTIGUOUS memory format (one copy, as before), so the upload, the plan's meta_input and every kernel see CHW-
  contiguous pictures -- keyframes and ref2va references alike (both go through `normalised`); the card is spared
  a copy per encode. SWEEP of every host picture permute (grep permute({2, 0, 1})): pipeline.cpp, train_stages.cpp,
  pixel_encoding.cpp, ltx_pipeline.cpp already make theirs contiguous or feed an op whose output is new
  (upsample/interpolate); minimax_h3_text.cpp's goes to upsample_bilinear2d on the host side of the text tower's
  own preparation; only H3's `normalised` handed a permuted picture to the card.
  AUDIT (e2860190): no defect. NIT, FIXED (this commit, rides the next build -- a no-op on today's path, so the
  running reading stands): `.to(float, Contiguous)` returns its input unchanged when no conversion is needed, so
  a float picture fed to `normalised` later would come back permuted; an unconditional .contiguous() follows (free
  after the uint8 copy). Verified by it: the plan key holds the input's layout (key_layout), so the layout change
  is a new key, never a stale plan; values unchanged; the sweep's claim holds.
  (b) FIXED, READ ON GLUCOSE 17:29-17:3x (build of e2860190, the same six keyframe jobs, run traces on): every run
  run_only 5 = to_end 6 - to_end_inputs 1 (the verdict's own equality: the runs PROVE), run_only_peak 0.0; each run
  trace has 360 allocations, the only unmatched ones the six 110,080 B instances kept to the stage's end --
  allocation #10, the pad's 1.7 MiB copy, is gone. (b) CLOSED. (a), the MOSS kept-term miss at latent 67x120,
  stays: its template verified at that binding (the repro, 16:1x), so the 12:57 miss was a run departing from a
  correct plan, watched with E45/E46 for its next occurrence.
**DEPLOY 12-24 13:03:00 local: glucose on 02ebac3f's code (E48 step 1 and its two audits; 073a9ba5's log-string
NIT rides the next build), build id 071efcd5213c9e10, MainPID 3994935, answering 13:03:12. The store is cold. To
read: a refused slot commit's named reason and "the plan's slot vacated, N MiB" (E48); E45/E46/E49 at their next
occurrence (the watch now delivers).**
- [ ] **E50** (FOUND 12-24 14:0x, the owner's prod log sweep) **Anima regional prompts with an uncapped region
  prompt fail planning: the region contexts cannot stack.** Six txt2img jobs on maltose 13:33-13:40 (novaFurryAM
  v40/v30; 35807487, 35807508, 35807541, 35807561, 35807596, 35807659) CANCELLED with `stage ...#6 failed: stage
  planning failed: Sizes of tensors must match except in dimension 0. Expected size 610 but got size 512 for tensor
  number 1 in the list` -- anima_dit_sample's plan build on every card. Cause: prepare_anima_text tokenizes without
  a cap (ComfyUI AnimaTokenizer parity), the in-DiT adapter pads a context UP to 512 and never cuts it
  (LLMAdapterImpl::forward), so one region's context was 610 long against another's 512, and the regional branch
  stacks them (`torch::cat(ctxs, 0)`, anima_pipeline.cpp) -- in the plan's trace and in the run alike. SDXL is not
  affected: its regions align by padding to the same 77-token chunk count with empty chunks (pipeline.cpp, A1111's
  convention). FIX (this commit), exact: the stack takes the longest region; the shorter are zero-padded only to
  stack; each region's own length goes into RegionalAttnState::region_lengths, and regional_attend narrows each
  region's keys and values back to it before its own attention -- each region attends over exactly the context it
  would have alone (the adapter's own padding to 512 included, which the model always sees). REJECTED: zero-padding
  the shorter regions and attending over the padding (changes their attention: extra zero keys enter the softmax);
  repeating each context to the lengths' LCM (exact for unmasked attention -- ComfyUI batches unequal conds so --
  but 610 and 512 make 156,160 tokens); capping the prompt at 512 (cuts what the user wrote; the single-prompt path
  is uncapped by parity). The old binary on maltose/sucrose/carbohydrate keeps failing such jobs until a rollout.
  AUDIT 1 (3032e796): no medium or high (exact in value: k_proj, v_proj and k_norm are per token, the padding
  narrowed off before the attention; the zero-size cat and plan::max add no guard; the narrowed views' copy
  decision is the attention use's own, planned). FIXED (this commit): the padded intermediates are released once
  stacked (they lived beside the stack through the whole denoise); regional_attend's length check runs before any
  work; an empty region list throws instead of reading front(); the dead clear() is gone; the state doc's shape is
  [N, L, dim]; "exactly" reads "equal in value" (the batched projection may round differently from a lone one).
  AUDIT 2 (f235b325): two NITs; <stdexcept> included (9b0401d7); the padded copies' release confirmed (the unpadded
  originals stay in the contexts cache, which the other conditionings reuse).
**DEPLOY 12-24 14:05:53 local: glucose on f235b325's code (E50 with audit 1, and E48; 9b0401d7's include rides the
next build), build id 790cee8681952a3f, MainPID 4121914, answering 14:06:05 (an intermediate 3032e796 build ran
14:03:29-14:05:53). Maltose, sucrose and carbohydrate keep E50 until the owner's rollout.**
**P3 READING 12-24 15:1x (glucose 790cee86 = E48+E50, 1.0 h since the 14:05 deploy, store cold):** GET /plan
settle_checks 2,950, differences 0, refusals 0, errors 0; run_verify 46 answers, 28 verified, 0 misses, 0 unsettled.
since.log: 0 template discards, 0 undeclared, 0 overdrawn, 0 execution overdrafts, 0 plan-proof, 0 [error], 0 plan
warnings, 0 slot commits refused (E48's reason not yet exercised), no Anima regional job (E50 not yet exercised on
glucose); 361 served regions. Answers: trace 259, template+check 157, template 91, template+verify 88,
template+run-verify 28, none 161. [pool-refusals] 620 none, 20 other-class. MOSS this first hour (R3/full/runs):
moss_dit_sample 34/50/368, moss_text_encode 23/32/369, moss_init_latent 3/9/375, moss_vae_decode 44/95/2590. Every op
0 discards. Items 5 and 9 OPEN (a cold store again); E45, E46, E48, E49, E50 OPEN pending their next occurrence on
glucose. P3 OPEN.
**THE DAY'S READING 12-24 15:4x (the owner: "answer the questions and finish the remaining design work"):** every
plan-offsets-run line in glucose's 15 logs since 12-23 22:42 (12,346 stage runs, 32 ops; three builds: 630d09c3,
071efcd5, 790cee86, and the trace boots). 21 ops clean (held, conflicts, unplanned, unscoped inputs, overdrawn,
undeclared all 0). CLOSED on it: (c8), both (c5g), E29 (above). The rest, by op: h3_image_encode overdrawn 2 /
undeclared 2 of 73 and moss_vae_decode undeclared 2 of 1,536 (E49); ltx_dit_sample conflicts 1 of 148 (E46);
h3_dit_sample unscoped_inputs 4 of 89 ((c5f) open); sdxl denoise_base off-program over its declaration 1 of 1,065
(12-23 22:18, stablemondaiSDG_v10's unet load: a 58.00 MiB transient-lifetime allocation past
declared_off_program 110.8 MiB -- E35's open case, one checkpoint); h3_vae_decode undeclared 3 of 85 and sdxl
text_encode conflicts 6 of 1,136 (to read, below); moss_dit_sample 40 of 1,695 and moss_dit_sample_hires 74 of 152
with held=1 (one 3.3 MiB span held past the pool's retirement, every one a SHADOW run, served=0 -- E51 below);
skipped>0 on moss_dit_sample 828, sdxl vae_decode 1,043, h3_dit_sample 89 runs (the cursor skipping a planned site
the run never asks: to read whether by design -- vae_decode's is skipped=1 on every run).
- [ ] **E52** (FOUND 12-24 15:xx, the day's reading) **apply_emphasis's device program depended on the prompt's
  values, so a run left its plan's program.** Six sdxl text_encode runs (12-23 23:21 cuda0; 12-24 07:24-07:25
  cuda1, five consecutive jobs) conflicted, all shadow runs (served=0, skipped=1, conflicts=1): `site 402
  aten::clamp at 236544 +236544 meets site 397 aten::mul at 236544 +236544, placed 3 before` -- the fp16 last-net
  clamp placed over a multiply still live. apply_emphasis (pipeline.cpp) multiplied by the renorm factor only when
  a branch on the measured means chose one (A1111's ratio, or `sound`), and skipped the multiply silently when the
  mean was under 1e-4 with ordinary weights; it reduced the token rows' sums only for weights that ask. A plan's
  trace reads no value (its means are 1): it always took the multiply. A run whose mean cancelled made one
  multiply fewer than its plan, and the cursor's placements after it no longer matched the lifetimes -- a conflict
  that, in a served region, would have put the clamp over a live tensor (the proof refused serving it: these were
  shadow runs). FIX (this commit): the device program is the same on every value -- the row sums are always
  reduced (read, synchronously, only when the weights ask), and the renorm always multiplies, by 1 when skipped
  (x * 1.0f is x exactly in IEEE arithmetic: no value changes). Cost: one [1,77,768] multiply and one [1,77]
  reduction per chunk on the skip paths. Every prompt now makes the program its plan traced. To read: sdxl
  text_encode conflicts 0 over a day.
- [x] **E51** (FOUND 12-24 15:4x, the day's reading; READ 15:xx; CLOSED 12-24 16:58, below) **MOSS denoise runs hold one tensor past the
  pool's retirement: a stage output the positional to_end rule does not see -- (c9) met.** 114 of 1,847
  moss_dit_sample / moss_dit_sample_hires runs over the day, every one a SHADOW run (served=0), held=1 with one span:
  `[site 4321 aten::add 8.0 MiB]` 60 runs, 6.2 / 6.0 MiB 16, `[site 4209 aten::add 0.9 MiB]` 12, `[site 3035
  aten::add 4.4 MiB]` 4 (end_region_locked_'s held_what) -- an add made in the sampler's step loop (the latent
  update), alive at the region's end where the plan freed it: the run keeps a pass's instance -- the stage's
  output -- longer than the plan's rule for that site. The rule is positional (plan_offsets.cpp add_rule: to_end =
  freed in the root body at or after the simulation's last own op, `trailing_`); a site made in a loop whose last
  pass's instance is the stage's output gets the loop's rule for every pass. This is (c9)'s own case ("a trace's
  outputs as such: a site flag `output` ... the to_end rule exact rather than positional"), seen on prod. Why one
  run in sixteen: to read beside the loop's settle (plan_repeat skipping settled passes), which decides which pass
  the plan's last instance is. FIX = (c9): the output flag stored with the variant (the store format's versioning
  researched first, as (c9) says) and to_end taken from it. Until then shadow runs only (a served region would hold
  its block past the stage, counted held, never overwritten: the region is released at its last live sub-span).
  CAUSE FOUND 12-24 15:xx (the held site read in the live store 047b3f8b: plan_eval_bench --sites / --loops): site
  4209 (aten::add, 2.0 MiB at 16:15:42) is made at body 7 op 169 of 174 of moss_dit_sample's sampler_steps loop and
  freed in the NEXT pass (the latent update carried forward); the loop compiled from 4 traced passes as head 2, a
  middle of 2, tail 0. StageCursor::planned_pass folds a run's middle passes onto the two middle bodies from the
  START (head + (pass - head) % 2): the run's last pass lands on the final planned pass only when its middle count is
  even; when odd it lands on the first middle body, whose instance's rule frees it in a next pass the run never
  makes -- held. Not the mapping's fault alone: alternating two bodies cannot both start after the head and end on
  the last for an odd count. The plan needed a TAIL: the last pass's update is the stage's output, never freed in the
  trace, and the compiler's escape rule (bound_free: a middle pass's allocation freed from outside its loop asks
  tail_need) saw only frees -- an allocation NEVER freed escaped it. FIX (this commit, plan_template.cpp): the rule
  is one helper (escapes) for both -- freed from outside the loop, or never freed (the trace's output) -- and each
  bounding round runs it over every never-freed allocation, so the sampler loop decides again with its last pass as
  a tail (head 2, middle 1+, tail 1 for a 4-pass trace), the run's last step walking the tail body at any count.
  To read: held 0 on moss_dit_sample(_hires); the perfect walk clean; no R3 or settle difference from the new
  layout. (This also settles (c9)'s case for loops: an output made in a loop is a tail; (c9)'s output flag remains
  for a root-body output's to_end, which the positional rule already gets right.)
  AUDIT 1 (fd87ae1d): HIGH, FIXED (this commit): the never-freed rule fired for EVERY never-freed allocation of a
  middle pass -- an accumulator (one output kept per step: a per-step list, a video's frames) asked a tail of n - h,
  which no decision can fit (h + t + 2 <= n with t >= n - h), so every such loop would have pinned to its traced
  count. Now only the loop's LAST traced pass's never-freed allocation escapes (the chain's end: a step loop's
  output), asking a tail of 1; an accumulator's middle passes keep their kept work as the middle body repeats it at
  any count. pin() names a never-freed allocation as such (kNeverFreed), not "freed outside the loop".
**REPRO ON GLUCOSE 12-24 16:10:53-16:12:17 (the owner: "answer ALL pending questions, build and test here"; 15
testset jobs, image_workers 4, all cuda0: a cold stablemondaiSDG_v10 SDXL load; two MOSS 1920x1072; a burst of
eight SDXL across four checkpoints and four MOSS at once; build 047b3f8b, (c5f) step 2):** 15/15 ok; 0 overdrafts,
0 undeclared, 0 overdrawn, 0 held, 0 conflicts, 0 unscoped inputs, 0 refused slot commits, 0 plan-proof, 0
[pool-refusals] other than none/other-class (the [vram-map] dumps in the window are wont_fit claim refusals at the
5-job cap, by design). READ FROM IT: (E35) every denoise_base that loaded declared its 110.8 MiB off-program and
carved exactly that (9 runs), the cold stablemondaiSDG load among them -- the 12-23 22:18 58 MiB was that one run's,
not the checkpoint's; (E49 moss) the testset's moss_vae_decode 48:2 at 1920x1072 = latent 67x120 -- the binding of
12:57's run-verify miss -- answered template+verify: R4 traced the binding in full and the template agreed, so the
template's sizes are right there and 12:57's miss was its RUN's (E46's class: a right plan, the run departing);
(E45/E46) no departure in a concurrent burst of twelve on one card. RETRIES (the arena's refused-then-retried
allocations) over the day: two runs (E46's ltx_dit_sample, one moss_dit_sample) -- not the departures' common cause:
E45's five runs and E49's three matched their program exactly (skipped 0, conflicts 0, unplanned 0, retries 0) and
still carved more (E45: the pool's reuse; E49 moss: 0.5 MiB of kept, the h3 1.7 MiB run-only). The departures stay
open, each now watched by its diagnostic ([pool-refusals] for a growth's cause, the offsets line for a program's).
  AUDIT 1 (752503db): no finding above LOW (x * 1.0f exact for every fp32, NaN and denormals included -- no
  fast-math or FTZ in the build; the A1111 and `sound` paths bit-identical; no other value-dependent device branch:
  the wmax scaling is host-only, the fp16 last net dtype-only). The key's l_rows / g_rows flags (the rows branch WAS
  keyed: the conflict was the renorm-skip branch's, which no key could see) no longer change the program -- DROPPED
  (sdxl_resource_plan.cpp; a coarser key, the same program), and tokenization.hpp's comment says only the host read
  depends on it; the row sums are released after their read (they lived through the multiply and the clamp); the
  older paragraph's "no row sums" reads "reduced but not read". (This commit.)
  AUDIT 2 (918ce886): no finding above NIT (the key drop safe: one trace function, the row-sum read a CPU transfer,
  the training emphasis a separate value-independent implementation; no store-version bump -- old keys miss). NIT
  fixed: the key comment moved above the chunk loop (it read as the unbraced `if`'s). Kept: emphasis_reads_token_rows,
  its one caller the host read.
- E48's SECOND QUESTION ANSWERED 12-24 15:xx (why the per-tensor fallback ran at 0.18 GB/s): NOT the fallback. Both
  paths restore through the same restore_module_from_host -> Weights::load_into -> PinnedStagingRing::copy_h2d; a
  slot only decides where the tensors land. The day's 1,806 loads: 33 under 1 GB/s, among them a gemma4-vision load
  at 11:50 on cuda0 with NO slot refusal (0.51 GB/s, 2,224 ms) and RealESRGAN loads at 0.04-0.12 GB/s (12:53-13:07)
  -- all on cuda0, the card running split lanes; the same gemma4 load ran 8.5-10.5 GB/s at 15:27-15:29 with the
  cards quiet. The slow H2D is the card's contention (the copy behind concurrent stages' work), the fallback beside
  it. E48's remaining question is the first (why a lone load's commit was refused), which its next refusal names. A
  load's H2D rate under contention is its own question (the stage plan's transfer_ms prices the link, not a
  contended one): recorded as E53.
- [ ] **E54** (FOUND 12-24 17:5x, the day's residual sweep while closing (c10')) **h3_dit_sample carves 4 run-only
  allocations every run, so its variant never proves and is never served.** Over the day's builds, per op the runs
  with run_only_peak > 0: h3_dit_sample 120 of 120 (0.1-1.2 MiB; every run to_end 5, to_end_inputs 0, run_only 9 --
  four allocations beyond the kept ones, all shadow runs: region_verdict misses each); h3_image_encode 3 of 96 (E49(b)'s
  pad copy, before its fix: 0 since); ltx_dit_sample 1 of 160 (2.0); moss_dit_sample 1 of 1,869 (4.0). Every other
  op 0. The class is E49(b)'s: allocations the card makes that the Meta trace does not (a kernel's internal copy of a
  non-contiguous input, a workspace). TO READ at the next deploy (batched with E53's): a run-trace capture of an H3
  job (conf plan_trace_dir on tmpfs), the four unmatched allocations' `o` / `c` lines resolved by
  run_trace_callers.py, then the fix at their cause as E49(b)'s.
- [ ] **E53** (FOUND 12-24 15:xx, E48's second question) **a model load's H2D rate collapses on a busy card, and
  the stage plan prices the uncontended link.** cuda0 (5090, split lanes): gemma4-vision 1,086 MiB at 0.18-0.51
  GB/s twice (12:23, 11:50) against 6-10.5 GB/s when quiet; RealESRGAN 32 MiB at 0.04-0.12 GB/s three times
  (12:53-13:07) against ~0.8 GB/s. TO READ: which stream the staging ring copies on (a copy queued behind another
  lane's kernels on a shared stream, or the legacy default stream's implicit sync with every blocking stream, would
  serialise it), whether two loads share the ring at once, and what the plan's transfer_ms assumes; then the fix
  (a dedicated copy stream per card, or the ring's chunks overlapped) and the pricing (a contended rate measured
  per card, never guessed).
  READ 12-24 15:xx: Weights::load_into copies on at::cuda::getCurrentCUDAStream -- the loading lane's own stream (a
  split lane's pool stream; the default stream on an unsplit card) -- through the card's ONE PinnedStagingRing
  (pinned_staging.cpp copy_h2d: waves of half the ring, each buffer's reuse waiting on its copy's event). So a load's
  H2D queues behind every kernel its lane enqueued for the stage before (the lane returns from a stage with its work
  still in flight), and its buffers wait behind any other lane's load on the card. DESIGN TO DECIDE (research first):
  a per-card copy stream for loads, the destination's readiness ordered by an event the lane's stream waits on before
  the stage's first kernel (fresh weight memory has no producer to wait for, but a reused span's last readers must be
  fenced -- the arena's record_use / pending-event machinery, E45's subject); and a contended H2D rate measured per
  card for the plan's transfer_ms.
  RESEARCH 12-24 17:4x: contention on the link itself costs ~30% (two copy directions in flight, a memory-heavy
  kernel -- NVIDIA developer forums, "Bandwidth contention of concurrent H2D & D2H memory copy", and "Data
  transfers are slower when overlapped"); the measured collapse is 20-50x (0.18 GB/s against 6-10.5), so it is not
  the link: it is QUEUEING. The ring copies on the lane's own stream, so a load's DMA waits behind every kernel the
  lane left in flight, and the ring's host thread blocks in cudaEventSynchronize before reusing a staging buffer
  whose DMA has not started -- every wave stalls behind the lane's previous stage. The established remedy is a
  dedicated copy stream with event ordering both ways (the copy waits for the destination's prior users, the
  consumer waits for the copy): PyTorch, "Cross-stream memory management: wait_event instead of record_stream"
  (devlog 2026-09-29) and its CUDA semantics notes; vLLM's prefetch offloader (event-based stream fork, static
  buffers). Our own BlockPrefetcher already copies on its own stream (block_prefetcher.cpp), its ring released
  under a fence that includes that stream (Arena::release_ring).
  DESIGN (decided; every question answered from the code):
  (1) A dedicated copy stream per card, owned by the card's PinnedStagingRing (one ring per card already):
  created once, non-blocking, the device's highest priority -- never from PyTorch's stream pool, whose
  round-robin can hand out a lane's own pool stream and queue the copy behind it again.
  (2) WHICH copies take it: a copy whose destination lies in the slot this thread is filling (Arena::commit_fill
  -> end_fill; a thread-local [base, base + slot bytes) beside t_filling_base) -- decided inside copy_h2d, so all
  ~20 load call sites (Weights::load_into, the families' slot loaders) take it with no change. Every other copy
  keeps the caller's stream (its destination's prior users are stream-ordered on that stream).
  (3) THE DESTINATION'S PRIOR USERS, fenced at commit_fill (the only moment a slot changes hands), by case:
  a fresh carve has none (no wait); a REFILL over a live occupant (plan.must_evict) -- its readers may still be in
  flight on any lane (unpin does not fence; forget_label is the host's claim only) -- the arena records an event
  on every lane stream (record_vacate_events_locked_, the vacate fence's own lister) and the copy stream waits on
  them; a slot VACATED and reclaimed -- its vacate fence's events (slot_fences_[base]) may still be pending -- the
  copy stream waits on those events. A fence that cannot be recorded refuses the commit (the band path), never a
  copy unordered against a reader. (Today's lane-stream copy orders a refill only behind its own lane: a reader on
  another lane was not fenced -- this closes that too.)
  (4) THE CONSUMER: after a fill copy's last DMA the ring records an event on the copy stream and the caller's
  stream waits on it (cudaStreamWaitEvent, enqueue-only, no host block); the stage's first kernel follows every
  load, so it reads complete weights. A later vacate of the slot records its fence on the lane streams AFTER that
  wait, so it covers the copy transitively; the copy stream is also added to the vacate fence's streams (the
  lister) for a fill abandoned mid-way.
  (5) PRICING: the plan's transfer_ms stays the uncontended rate (the link's ~30% contention is a cost estimate's
  concern, not a fit's); the collapse is removed at its cause, and the ring's ev_block_ns / transfer rates read
  per card show whether any remains.
  NOT IN THIS STEP (follow-up after its reading): band-path weight loads (a fill refused, a slotless load) --
  their destinations are band allocations whose idleness rests on the arena's per-block stream fences; they keep
  the caller's stream until a reading shows how much load traffic goes that way.
  IMPLEMENTED (this commit). One refinement found while writing it: ONE fill stream per card would let a refill's
  wait (every lane's work enqueued at its commit) delay every other lane's fresh fill queued behind it on the
  same stream -- head-of-line blocking across lanes. So each LANE has its own fill stream
  (PinnedStagingRing::fill_stream(device, lane stream), made on first use, kept for the process), commit_fill takes
  the committing thread's (the hook set_fill_stream_of, main.cpp: the current stream's), orders the slot's prior
  users onto it, and keeps it thread-locally with the fill's range (t_filling_stream / t_filling_end);
  copy_h2d asks Arena::fill_stream_holding(dst, bytes) and copies on exactly the stream that was fenced -- never a
  stream it guesses. The vacate lister adds every fill stream made (fill_streams). Telemetry: the ring's
  fill_transfers (GET status' staging rows) beside transfers, ev_block_ns and the rates: the reading's measure.
  Files: pinned_staging.hpp/.cpp, cuda_arena.hpp/.cpp (commit_fill, end_fill, fill_stream_holding), main.cpp,
  http_server.cpp.
**P3 READING 12-24 13:1x (glucose 071efcd5 = E48, 10 minutes since the 13:03 deploy, store cold):** GET /plan
settle_checks 2,257, differences 0, refusals 0, errors 0; run_verify 1 answer, 0 misses. since.log: 0 template
discards, 0 undeclared, 0 overdrawn, 0 execution overdrafts, 0 plan-proof, 0 [error], 0 plan warnings, 0 slot
commits refused; 28 served regions. Answers: trace 95, template+verify 34, template 6, template+check 5, none 25.
[pool-refusals] 142 none, 6 other-class. Every op 0 discards; a cold store's first minutes (moss_dit_sample 12 full
of 38, moss_text_encode 9 of 45). The previous build's last window (630d09c3, 11:13-13:03) held E49's three proof
failures (11:37, 12:57, 12:58), recorded above. Items 5 and 9, E45, E46, E48, E49 OPEN. P3 OPEN.
- E42 PROVEN ON GLUCOSE 12-23 19:55 (build 0bebd8745e474beb = 3a21e2c8's code): the same H3 img2img vision job --
  h3_text_encode declared_off_program_mib 31.9 (was 23.4) and off_program_peak_mib 31.9, the off-program class's
  carved bytes equal to the load measure's pool exactly; undeclared 0, 0 overdrafts, job ok. (A shadow run: its kept
  carve 0.3 MiB, its kept instances sharing the program's freed blocks as a shadow region allows; a served region
  segregates them.)
**DEPLOY 12-23 00:42:25 local: glucose on ede06b02 (E39/E40 diagnostics after two audits), answering 00:42:37,
0 error lines.** The plan store restarts cold (keyed by build); the P3 window restarts with it, and every P3 reading
from now counts `[execution-overdraft] ... kind=` per op (E39's method) beside discards and settle results.
**DEPLOY 12-23 01:26:47 local: glucose on 4cc01754 (E40's self-arming growth trace after four audits).** The plan
store restarts cold again; the P3 window restarts at 01:26. The next SDXL LoRA job on glucose: its first segment
names the unsimulated blocks, the second's graph pool logs each one's growth with its stack (`[pool-growth]
side=stage traced=1`), and from that stack E40's fix is designed.
**P3 READING 12-23 01:13 (ede06b02, 0.5 h cold since 00:42).** GET /plan: settle_checks 2,991, differences 0,
refusals 0, errors 0. 0 discards, 0 undeclared, 0 overdrawn (124 regions served), 0 [plan] warnings or errors,
0 [error] lines. E38: run_verify_answers 8, run_verified 12, misses 0, unsettled 0 (verified exceeds answers by
design: a memo answer of a run-verify plan carries its verification and its run verifies again; r3_pass records
values in sets, so a repeat changes nothing). E39 (the new method): `[execution-overdraft] kind=` 10, all one
LoRA job's train_sdxl_segment (E40, read above, its trace written); no inference op overdrew. The [stage-plan]
answer field (E39) reads: memo 284 (13 served), exact-memo 52 (7 served), none (built outside plan_stage) 73.
Per op, R3 / full traces / runs in the first half hour: moss_dit_sample 22/50/267 (8.2%), moss_text_encode
22/45/261 (8.4%), moss_vae_decode 20/68/1,722 (1.2%), vae_decode 227/520/5,634 (4.0%), vae_encode 62/110/1,628,
rrdb 26/76/486, denoise_base 1/14/181, denoise_hires 2/5/32 -- a cold store's first half hour, comparable with
the earlier boots' first hours, not yet a trend. No item closes: items 5 and 9 read at the next readings.
**P3 READING 12-23 02:2x (4cc01754, 1.0 h cold since 01:26).** GET /plan: settle_checks 4,092, differences 0,
refusals 0, errors 0. 0 discards on every op, 0 undeclared, 0 overdrawn (221 regions served), 0 plan-proof lines,
0 [plan] warnings or errors, 0 [error] lines. E38: run_verify_answers 25, run_verified 13, misses 0, unsettled 0.
E39: `[execution-overdraft] kind=` 0 (no training job ran; no inference op overdrew). [stage-plan] answer field:
memo 554 (43 served), none 137. Full traces per hour, hour 1 -> hour 2 (R3/full/runs): moss_dit_sample 27/45/201 ->
22/29/187, moss_text_encode 21/37/199 -> 10/17/192, moss_vae_decode 6/43/1,582 -> 18/46/1,227, vae_decode
312/745/9,866 -> 52/128/6,843, vae_encode 32/126/1,197 -> 48/85/2,605, denoise_base 11/40/321 -> 1/12/215, ltx ops
5-8 full traces -> 0-8 -- full traces falling on every high-volume op as the cold store fills. Template answer share:
moss_dit_sample 98%, moss_text_encode 54%, moss_init_latent 70%, vae_decode 42%, denoise_base 49%. No item closes
yet: one hour of a cold store is not settled; items 5 and 9 (MOSS) read again at the next reading.
**P3 READING 12-23 05:13 (4cc01754, 3.7 h since 01:26).** GET /plan: settle_checks 11,222, differences 0, refusals
0, errors 0. 0 discards on every op (23 ops, 79k runs), 0 undeclared, 0 overdrawn (837 regions served), 0 plan-proof,
0 [plan] warnings or errors, 0 [error] lines. E38: run_verify_answers 166, run_verified 107, misses 0, unsettled 0.
E39: `[execution-overdraft] kind=` 0. [stage-plan] answer: memo 1,698 (313 served), none 448. Full traces per hour
(hours -2, -1, 0) against runs -- load rose 3x into the morning, so the rate per run is the reading: moss_dit_sample
25/171 (14.6%), 44/496 (8.9%), 90/829 (10.9%); moss_text_encode 13/176 (7.4%), 42/488 (8.6%), 56/816 (6.9%);
moss_vae_decode 3.5%, 3.2%, 2.3%; vae_decode 1.9%, 2.8%, 4.5%; rrdb 25%, 16%, 10%; denoise_base 5.6%, 7.6%, 5.4%.
CORRECTED the same hour (the first draft blamed E32, which is deployed since 12-22 13:16 and closed item 3): the
MOSS rates are NEW-KEY traces. Per 40-minute snapshot window, moss_dit_sample new keys / R3 traces: +20/+27,
+4/+12, +7/+10, +11/+22, +16/+47, +8/+11 (76 keys, 131 R3 in 3.7 h: 1.7 R3 a key, each new key's division entry and
first range gaps before its variant is proven by 3 runs); moss_text_encode +12/+21, +2/+2, +6/+8, +6/+27, +14/+26,
+4/+4 (52 keys, 92 R3). Before E38 (held boot d19f49de, 19:13-21:13) the same op took +5 keys and +144 R3: ~29 R3 a
key, recurring on existing keys as record values arrived. The recurrence is gone; what remains follows the key
arrival rate, and the key arrival follows the job mix the DiT and text keys hold by design (stage_param_reads: the
DiT reads ALL, the text encoder Prompt -- LoRAs, steps, cfg). Template answer share: moss_dit_sample 98%,
moss_text_encode 71%, moss_init_latent 69%, vae_decode 49%. E38 CLOSED (below). Items 5 and 9 stay open: 0
discards, their R3 now one-to-two per new key, closing when new keys per hour saturate (as moss_vae_decode's did,
+80, +36, +14 an hour, item 3) -- read at the next readings on this boot.
**P3 READING 12-23 07:13 (4cc01754, 5.7 h since 01:26).** GET /plan: settle_checks 17,739, differences 0, refusals
0, errors 0. 0 discards on every op, 0 undeclared, 0 overdrawn (1,585 regions served), 0 plan-proof, 0 [plan]
warnings or errors, 0 [error] lines. E38: run_verify_answers 324, run_verified 187, misses 0, unsettled 0. E39:
`[execution-overdraft] kind=` 0. R3 / full / runs per hour (h-2, h-1, h0): moss_dit_sample 58/85/774 (7.5%),
44/69/880 (5.0%), 32/51/514 (6.2%); moss_text_encode 3.9%, 3.2%, 2.5%; moss_vae_decode 0.7%, 0.2%, 0.5%; vae_decode
2.9%, 0.5%, 1.3%; rrdb 9.3%, 1.5%, 3.2%; denoise_base 0.2%, 0.6%, 0.2%. Key growth per hour (new keys / R3):
moss_dit_sample +20/+29, +11/+20, +15/+43, +27/+50, +18/+48, then +8/+15 in the last 40 min (109 keys, 207 R3:
1.9 a key over the boot, 2.7 in the morning's busiest hours); moss_text_encode +12/+23, +8/+8, +10/+39, +16/+26,
+18/+27, +6/+6 (78 keys, 133 R3: 1.7 a key). Both ops' traces track their key arrival, which has not saturated
(+18 keys an hour at the morning's traffic): items 5 and 9 OPEN, 0 discards, read again at the next readings.
Template answer share: moss_dit_sample 98%, moss_text_encode 74%, moss_vae_decode 47%, vae_decode 55%,
denoise_base 53%, rrdb 53%.
**P3 READING 12-23 09:2x (4cc01754, 7.7 h since 01:26).** GET /plan: settle_checks 24,747, differences 0, refusals
0, errors 0. 0 discards on every op, 0 undeclared, 0 overdrawn (2,495 regions served), 0 plan-proof, 0 [plan]
warnings or errors, 0 [error] lines. E38: run_verify_answers 435, run_verified 269, misses 0, unsettled 0. E39:
`[execution-overdraft] kind=` ONE, a defect: job 35768064 ltx_dit_sample cuda0 09:07:46, workspace, 36,007,424 B
over plan across 122 allocations (plan 1,203,765,248; peak 1,239,772,672), on a remembered TEMPLATE answer (the
08:18 [plan] line for 536x536 on cuda0 said template; 4cc01754's answer field says only "memo"). Read with E37
(below, the first data on the fix): the same run's workspace granule slack peaked at 833.9 MiB -- 630.2 MiB of it
on the stage's own 456 workspace spans (1,148.2 MiB) -- where every other ltx_dit_sample run peaked 1.8-7.1 MiB.
METHOD CHANGE: GET /plan's `keys` is the in-memory template table (Cache::templates_, an LruMap of
kTemplateEntries = 2048), FULL by 09:00 (keys 2048, memo_entries 4096): a key forgotten there is read
again from the disk store with its variants and proof (Cache::entry), so nothing is lost, but the per-op `keys`
FELL (moss_dit_sample 127 at 08:50 to 115 at 09:10) and no longer counts key arrival. Key arrival is read from
the disk store from now on (models/cache/plans/<build>/k, one file a key, its op in the key text): moss_dit_sample
131, moss_text_encode 90 (of 2,219). R3 / full / runs per hour (h-2, h-1, h0): moss_dit_sample 32/51/476 (6.7%),
21/32/431 (4.9%), 36/55/650 (5.5%); moss_text_encode 2.8%, 2.3%, 1.8%; moss_vae_decode 0.6%, 0.3%, 0.4%; vae_decode
1.5%, 1.0%, 1.9%; rrdb 5.2%, 1.1%, 5.5%. moss_dit_sample since 07:13: +22 keys (disk) and +57 job R3, 2.6 a key,
as before; its coverage probes ran 1,265 R3 traces this boot against 264 jobs' (probes are never run-verified,
by design: no run checks a probe's answer). New keys an hour fell to about 11 (from 18): items 5 and 9 OPEN, 0
discards, read again at the next reading. Template answer share: moss_dit_sample 98%, moss_text_encode 77%,
moss_vae_decode 50%, vae_decode 60%, denoise_base 53%, rrdb 60%.
- [ ] **E32** (FOUND 12-22 07:2x, this reading) **MOSS ops OVER-KEYED: every MOSS op's key holds the whole job.**
  A stored moss_vae_decode key (models/cache/plans/a4dd435c.../k/c1334114...key) holds `loras=3;lora.0=<hash>;
  lora.1=..;lora.2=..`, `steps=40`, `cfg_scale`, `denoising_strength`, `mask_blur`, `regional_mode`, `frames`, `fps`
  ... (key_generate_request: `reads_job` is true for EVERY MOSS op, image_family_resource_plan.cpp:721, and
  plan::key_loras for every op, :690). A VAE decode reads none of them: each new LoRA set, step count or CFG makes a
  new decode key -- its "no variant yet" trace (~200 ms on the job's path) and then its unread symbols' range
  records (each new extreme of a prompt length the decode never reads: about 2 ln n records per key in n jobs),
  so MOSS's trace rate follows the job mix, never the store's fill. Safe (over-keying never answers a wrong plan)
  but it is the gap P3's items wait on. DESIGN DIRECTION (research below): key what the replay READS, not what
  it might -- the read set recorded by the trace itself (constructive/verifying traces: Mokhov, Mitchell, Peyton
  Jones, "Build Systems a la Carte", ICFP 2018, and Shake's dynamic dependencies), not a hand list per op.
  RESEARCH: a cache whose key is what the computation READ is the state of the art in two fields. Build systems:
  Shake, Bazel and Cloud Shake key a step by the dependencies its last run recorded (verifying / constructive
  traces; Mokhov, Mitchell, Peyton Jones, "Build Systems a la Carte", ICFP 2018 and JFP 2020; Spall, Mitchell,
  Tobin-Hochstadt, "Build Scripts with Perfect Dependencies", OOPSLA 2020: reads found by tracing). Compilers:
  TorchDynamo guards a compiled graph only on what the traced path touched (the guard tree's accessors, PyTorch
  devlog "Inside torch.compile Guards", 2025-06): an untouched attribute changes nothing. Both RECORD reads by
  instrumenting access (a file system / the Python frame). Here the reads are plain C++ members of GenerateParams,
  read across every pipeline: instrumenting them would wrap every field of the request type the whole daemon and
  the bot API use -- rejected. What the repo already has is the plan registry (FB_GENERATE_PARAMS_PLAN: every field
  classed, a new one not compiling unclassed) and SDXL's convention (each SDXL planner keys what it reads,
  sdxl_resource_plan.cpp). And the net that catches an unkeyed read already runs on prod: the periodic check and
  the settle check re-trace with the JOB's own request and compare (compare_plans) -- a field the key leaves out
  that moves a plan is a settle difference (a defect, raised, discarded), Dynamo's recompile in our terms.
  DECISION: the registry gains a GROUP per field (who consumes it): Canvas (width, height, hires_upscale,
  hires_width, hires_height), Prompt (embeddings; with it the LoRAs, the text factors, the prepared text's
  structure and the prompt-length symbols), Schedule (steps, denoising_strength, hires_steps, hires_denoise,
  sampler/scheduler and their words, flow_shift: the sigma list), Guidance (cfg_scale, prediction, zsnr, the
  cache intervals, fbcache_override, regional_*, refine_*, passes), Noise (subseed_strength), Sources
  (init_image, end_image, ref_images, ref_max_edge), Mask (init_mask, inpaint_fill, mask_blur, inpaint_full_res*,
  mask_invert, soft_*), Vae (vae_dtype, vae_tile_*, vae_enc_tile_batch), Upscale (upscale_tile_batch,
  hires_upscaler), Video (frames, fps, video_cq). ONE table by StageStep (stage_param_reads, every family's step
  meaning the same thing) from the stage bodies read 12-22 (MOSS, Anima, Z-Image, Flux2: each body's `req.` reads
  and its helpers': sizes(req), prepared_picture, inpaint_only_masked, moss_schedule / build_anima_schedule):
  TextEncode Prompt; InitLatent Canvas+Sources+Mask+Schedule+Noise+Vae; InpaintEncode, VaeDecode(Final)
  Canvas+Sources+Mask+Vae; HiresEncode Canvas+Schedule+Vae; HiresLatent Canvas+Schedule; EnhanceSource,
  EnhanceEncode, RefEncode Canvas+Sources+Vae; every other step (the DiT, the denoise, connect) ALL. The table
  drives the key (key_generate_request's fields, key_loras, the text factors, key_moss_text / key_anima_text) AND
  the template's symbols (a step without Canvas binds no latent/hires symbols, one without Prompt no prompt
  lengths): the unread symbols that made E32's range records are not bound at all. Groups, not single fields: a
  group is a consumer, so a stage reading one field of it keys its neighbours too (few values each) -- coarser
  and safer than a per-field list. Kept over-keyed on purpose: the text op keeps key_moss_text whole (its schedule
  part, steps' 20/30/40/50, a handful of keys). The net: the periodic and settle checks (any difference a defect,
  read in every P3 reading).
  STATUS 12-22 08:xx: WRITTEN 2fe2a997 (registry groups, stage_param_reads, image_family_resource_plan.cpp:
  the key's groups, LoRAs / text factors / prompt structure only with Prompt, ImageSizeLayout.canvas and the
  prompt symbols by the table). Building (no deploy: glucose's P3 boot held); audit running. Expected at deploy:
  moss_vae_decode / moss_hires_encode / moss_init_latent new keys per hour fall to the canvas mix (vae_decode's
  pattern: 0-6/h after 2 h), their "(unread)" R3 reasons gone, 0 settle differences.
  AUDIT 2fe2a997 (Sonnet, 12-22): no read outside a step's groups found (every MOSS, Anima, Z-Image, Flux2 stage
  body and helper traced). MEDIUM -- Canvas bound BOTH latent pairs where a step reads one or none (moss_hires_encode's
  `moss.latent_h (unread)` 506, the E32 symptom, would persist; a reference / enhance source binds four sizes it never
  reads): FIXED 228bc208, canvas_pairs(step, decode_hires) binds per pair -- text, enhance source, reference none;
  init latent, enhance encode the base; inpaint encode (planned at the hires canvas) and hires encode the hires; a
  decode the latent it decodes; hires latent and the samplers both. LOW -- the prepared picture keyed for steps that
  read no source or mask (txt2img and img2img text keys apart): FIXED, key_anima_image only with Sources or Mask.
  LOW -- MOSS's sampler daemon settings keyed on VAE steps: FIXED, only with Guidance (the edit layout and adapter
  stay: the references' preparation reads them). LOW -- ParamReads::all_read unused: REMOVED. LOW -- a 145-char
  comment line: rewrapped. NITs -- the duplicated moss/anima template tails and size parsers: ONE helper each
  (add_image_template_sizes, read_image_template_canvas); stage_param_reads computed once, passed to the templates;
  the redundant `reads_prompt` key field dropped; stale comments; the registry's group column documented, and a
  static_assert per field that Irrelevant <=> group None.
  AUDIT 228bc208 (Sonnet, 12-22): MEDIUM -- a coverage probe of a BASE-latent decode was always refused: the bound
  pair (canvas_pairs' decode_hires) was read off the PROBED sizes against the stage's real latent (base(probe) !=
  real: "hires"), while the structure template from the unprobed request said "base": names differ,
  PlanProbeRefused. FIXED 8ad8cf7f: the templates take the stage's own unprobed request (`structure`) for what an
  input IS; both the probed template and its structure use it (one make_template). LOW -- moss_edit_layout and the
  adapter flag keyed on every step on a wrong premise (only run_sampler's prepare_references reads the layout; no
  replay reads the adapter test): FIXED, keyed with Guidance. NITs: a stale parameter name in a comment;
  ImageSizeLayout's pairs default unbound (set only by add_image_template_sizes).
  AUDIT 8ad8cf7f (Sonnet, 12-22): HIGH -- the fix moved the defect one level down: a probe plans PHANTOM inputs at
  the probe's sizes by recursing, and the recursion read the decode's kind off the phantom against the UNPROBED
  base (base latent read as hires, planned as a hires decode). FIXED dbead6c8: the kind is decided once, at the stage's
  own inputs against its own request (ImageTemplate::decode_hires), and carried into the phantoms' planning
  (image_family_plans' known_decode_hires); the phantoms take the template's own shapes at the probe's sizes;
  the structure template and its names check removed (both agreed by construction: LOW, dead); the unprobed
  request is copied only under a probe that has not yet decided (LOW: a second GenerateParams copy per plan).
  AUDIT dbead6c8 (Sonnet, 12-22): no defect above LOW; both levels traced for every templated step, the recursion
  bounded (`!differs`), non-probe planning identical. LOW -- the unprobed copy made for every step under a probe:
  FIXED, only for a decode (the one reader). NIT comment: FIXED. LOW (pre-existing, ACCEPTED) -- a decode whose
  base and hires latents have one shape reads as base: the two decodes are then one plan (same sizes, same body),
  so the kind cannot change a byte. NIT -- no offline test of the probe path (two of this chain's misses went
  through it): the path needs a job's stage, prepared model and owner (no plan_rules_check harness reaches it);
  its PROOF is the deploy reading: GET /plan `outcomes.probe` of moss_vae_decode / anima_vae_decode -- probes
  planned, 0 `not_plannable` refusals where the job's decode was base and the probe's size differs, and the
  probe keys' `moss.decode_hires` matching the job's decode.
  BUILT e753a994 (exit 0, 12-22). No offline check reaches the image-family planners (plan_rules_check has none:
  they need a job's stage and prepared bundle), so E32 is proven on glucose at the next allowed deploy (with 9f(B)
  steps 1-2): (a) new keys per hour for moss_vae_decode / moss_hires_encode / moss_init_latent fall to the canvas
  mix; (b) no "(unread)" R3 reason on a step that binds no such size; (c) 0 settle differences (the net for a read
  the table misses); (d) the probe outcomes above. Then E32 closes.
  READING 12-24 15:xx (glucose's logs since 12-23 20:00): (c) 0 settle differences on every reading (holds); (a) new
  keys an hour for moss_vae_decode 4-138, moss_hires_encode 18-99, moss_init_latent 2-102 -- the canvas mix, E47's
  layout split gone since 05:22; (b) FAILS on one step: moss_dit_sample_hires traced 324 times today, 811 in 40 logs,
  for "symbol moss.latent_h / latent_w (unread) outside its verified range" -- the hires denoise's key still bound the
  BASE canvas pair (canvas_pairs' default {true, true} for every step not listed), which its program never reads (its
  inputs are the hires latent: moss_template's shapes). The base denoise reports no unread hires size in the same
  logs: left as it is. FIX (c27a001f): canvas_pairs gives DitSampleHires the hires pair only. To read: 0 unread
  reasons on moss_dit_sample_hires, then E32 closes.
  AUDIT 1 (c27a001f): no correctness finding (the hires denoise reads no base size -- run_sampler uses the prompt
  lengths and tensor shapes only; the unbound pair's Dims are read by no hires path, as for every step already
  unbound; Anima's hires denoise likewise, its regional masks from x_init's own dims; only MOSS and Anima call
  canvas_pairs). MEDIUM, FIXED (this commit): the BASE denoise bound the hires pair the same way, unread by the
  same reading of run_sampler -- the claim "the base denoise reports no unread hires size" was the logs' silence (no
  out-of-range hires value had met it), not proof: DitSample now binds the base pair only. The comments say a
  denoise samples at its own canvas only; the stacked case comment is the function's header now.
  AUDIT 2 (a481fb49): no findings (both families' base denoise traced: run_sampler reads the prompt lengths only,
  Anima's regional masks from x_init; the default branch now covers only HiresLatent, which reads both pairs). LOW
  adopted: E32's closing reading covers moss_dit_sample, moss_dit_sample_hires and anima_dit_sample(_hires) -- 0
  "(unread)" R3 reasons on each, and any one names a size a denoise reads that this reading missed.
**DEPLOY 12-24 15:39 local: glucose on e89ef2bd's code (E52 with its two audits, E32's canvas pairs for both
denoises, E50's include, E48's log string), build id b4eb862d11b72dd9, MainPID 132722, answering 15:39:38. The store
is cold. (c5f)'s step 2 (6a2a2f0f) waits for its audit before its build: it changes the cursor every served run
walks.**
**P3 READING 12-22 05:1x local (glucose on 75495ecd since 01:51, ~3.4 h, the held boot).** settle_checks 13,142,
differences 0, refusals 0, errors 0; 0 discards on every op (snapshot record since 12-20 06:29Z) and 0 `template
discarded` / 0 `[plan]` warning or error lines in this boot's log. Full traces per boot hour (h1 01:52-02:52, h2
-03:52, h3 03:52-05:1x, ~1.4 h): vae_decode 638 / 618 / 226, moss_vae_decode 419 / 337 / 397, vae_encode 168 / 57 /
60, rrdb 100 / 76 / 79, moss_init_latent 78 / 68 / 50, moss_text_encode 72 / 70 / 58, moss_dit_sample 72 / 77 / 60,
denoise_base 41 / 18 / 11, denoise_hires 23 / 8 / 13, text_encode 23 / 19 / 14, moss_hires_encode 40 / 18 / 40.
SDXL vae_decode, vae_encode and denoise_base fall (the cold store filling); the MOSS ops and rrdb hold near flat, their
last-hour kinds R3 coverage ("a symbol's range" 193 of moss_vae_decode's, "a division entry") and "periodic check"
(vae_decode 127 of 152 in the last hour: the periodic re-check, not a coverage gap). The early-morning traffic fall
(fleet done30m 382 -> 244) confounds raw rates, so the next reading divides traces by runs. Template share: tagger
100%, moss_dit_sample 98%, moss_text_encode 89%, moss_init_latent 73%, moss_vae_decode 64%, ltx_text_encode 64%,
gemma4_vision 54%, vae_encode 51%, vae_decode 50%, denoise_base 49%, rrdb 44%, text_encode 7%. No item closed:
items 3, 4, 5, 8, 9, 11, 12 show 0 discards but their trace rates have not settled (MOSS/rrdb R3 "symbol's range"
still the leading kind). The boot stays held.
**P3 READING 12-22 03:1x local (glucose on 75495ecd since 01:51, 80 min, the held boot).** settle_checks 6,362,
differences 0, refusals 0, errors 0; discards 0 on every op in the snapshot record and 0 `template discarded` / 0
`[plan]` warning or error lines in this boot's log. The boot's store is NEW (each build id its own store), so its
first hour re-traces every key: traces this boot by op (answers / traces) -- vae_decode 611 / 873, moss_vae_decode
833 / 564, vae_encode 80 / 168, rrdb 48 / 100, moss_init_latent 211 / 117, moss_text_encode 1,054 / 107,
moss_dit_sample 6,332 / 108, denoise_base 38 / 48, text_encode 2 / 30; "no variant yet" and R3 coverage the kinds
(the cold store's fill). The rates' fall is the reading items 3, 4, 5, 8, 9, 11, 12 wait for: the next readings
of this same boot (no build deployed until then).
**P3 READING 12-22 01:0x local (glucose on 09f533ea, a 15-minute caller capture boot since 01:03).** settle_checks
3,793, differences 0, refusals 0, errors 0; discards 0 on every op in the snapshot record; 0 `template discarded` and
0 `[plan]` warning or error lines in each of tonight's six boots since 23:54. No item closed: the capture boots
restart glucose every 15-40 minutes; items 3, 4, 5, 8, 9, 11, 12 wait for a boot that holds for hours (after the
captures end).
**P3 READING 12-21 22:5x local (glucose on 0cf29b2a, the op-named capture boot since 22:45).** settle_checks 4,538,
differences 0, refusals 0, errors 0; discards 0 on every op in the snapshot record and 0 `template discarded` /
`[plan]` warning or error lines in this boot's log. Template answers vs traces in the record: tagger 5,044 / 0,
moss_dit_sample 3,872 / 65, vae_decode 1,853 / 1,771, vae_encode 558 / 394, moss_vae_decode 460 / 311, moss_text
410 / 50, rrdb 178 / 156, moss_init_latent 138 / 67, denoise_base 45 / 61, denoise_hires 10 / 35, text_encode
5 / 45, the H3 and LTX ops a few each. The 22:03-22:21 boot's 18 denoise refusals (`convolution geometry omitted`,
the reverted channels-last change, all 18 jobs finished on other burrows) were runtime invariants, not plan
discards or settle differences. No item closed: tonight's builds restarted glucose again; items 3, 4, 5, 8, 9, 11,
12 wait for a boot that holds for hours.
**P3 READING 12-21 21:2x local (glucose on 83386acb, the op-named capture boot since 20:56).** settle_checks 2,851,
differences 0, refusals 0, errors 0; discards 0 on every op in the snapshot record since 12-20 06:29Z and 0
`template discarded` / `[plan]` warning or error lines in this boot's log. Template share in the record: tagger 100%,
moss_dit_sample 98%, moss_text_encode 92%, moss_ref_encode0 73%, moss_init_latent 59%, sdxl vae_decode 41%,
vae_encode 40%, denoise_base 38%, moss_vae_decode 38%, gemma4_vision 33%, rrdb 27%; 0% (every run traced, "no
variant yet") for text_encode, denoise_hires, the H3 and LTX ops and the MOSS hires/enhance ops. The last-hour trace
rates are negative -- the counters restarted with tonight's (c10)/(c11) boots -- so no rate can be read. No item
closed: items 3, 4, 5, 8, 9, 11, 12 still wait for a boot that holds for hours.
**P3 READING 12-21 19:13 local (glucose on 2f435630 since 19:10, three minutes).** settle_checks 0 (the boot is
three minutes old), differences 0, refusals 0, errors 0; discards 0 in the snapshot record and this boot's log; 0
`[plan]` warning or error lines. No item closed: today's (c8) / 9f (B) builds restarted glucose eight times since
14:19 -- the next readings compare this boot's hours once it holds.
**DEPLOY 12-24 17:32:40 local -- THE UNDISTURBED RUN: glucose on faa3c240's code (6ec0aee8's tree; E36 step 3
and its four audits, E49(b) and its NIT, E51), build id 249bd4e8be4eae8f, MainPID 415449, full plan_rules_check
PASSED, run traces off (conf plan_trace_dir removed). No restart from here unless a real defect needs one: P3's
items read their traces settle over hours of this build. P3 window start for p3c.py: 2026-12-24T23:32 UTC.**

**P3 READING 12-24 17:13 local (glucose rebooted onto each of today's builds -- E36 step 3's rounds -- last boot
0.2 h: the plan store is keyed by build id, so every build starts its traces afresh).** settle_checks 310,
differences 0, refusals 0, errors 0; 0 discards in the snapshots or the log's [plan] lines since 16:55. Per op over
the 0.2 h (R3 / full traces / runs; template-answer share): moss_dit_sample 13/30/109 (91% template answers),
moss_text_encode 18/26/115 (40%), moss_vae_decode 33/102/1257 (36%), moss_init_latent 3/7/343 (70%), vae_decode
19/112/448 (12%), denoise_base 0/2/8 (48%), denoise_hires 0/2/10 (42%), h3_dit_sample 2/3/21 (18%), h3_text_encode
2/3/21 (33%), rrdb 0/52/195, vae_encode 0/42/210, moss_hires_encode 0/22/88 (template answers 0%: these three trace
per binding -- their template share is item 5/9's open question). Traces cannot settle within a boot of minutes:
items 3, 4, 5, 8, 9, 11, 12 stay open until a build runs undisturbed for hours (after E36 step 3's reading closes
today's build rounds); P3 open.

**P3 READING 12-21 17:13 local (glucose on 2cff7620 since 16:02, 71 min).** settle_checks 11,158, differences 0,
refusals 0, errors 0; discards 0 in every op of the snapshot record and this boot's log; 0 `[plan]` warning or error
lines. Answer share on this boot (answered / traced): moss_dit_sample 9,538 / 155, moss_text_encode 1,583 / 143,
moss_vae_decode 1,912 / 760, moss_init_latent 765 / 133, SDXL vae_decode 2,563 / 2,193, vae_encode 738 / 615,
denoise_base 98 / 145, text_encode 11 / 91, rrdb 242 / 324, ltx_vae_decode 46 / 262. SDXL's vae and text ops and
ltx_vae_decode still trace about as often as they answer in the first hour of this boot (why the first hour traces
this much -- coverage per boot, or new geometries -- is read at the next reading, against hours 2-4). No item closed: the boot is an hour old; this
build stays up (the next build is held) so the next P3 reading compares hours 2-4 against this one.
**P3 READING 12-21 15:2x local (glucose on 7b848371 since 15:11).** settle_checks 158, differences 0, refusals 0,
errors 0; discards 0 in every op of the snapshot record and this boot's log; 0 `[plan]` warning or error lines.
No item closed: the (c7')/(c7'') fixes restarted glucose at 14:19, 15:00 and 15:11, so no boot has held long enough
for the trace rates of items 3, 4, 5, 8, 9, 11, 12 to settle.
**P3 READING 12-21 13:15 local (glucose on 5476f190 since 12:29; the capture boot for (c5g) about to start).**
settle_checks 6,029, differences 0, refusals 0, errors 0. Discards 0 in every op and in all twelve boot logs of
today since 09:18; 0 `[plan]` warning or error lines. Template share: moss_dit_sample 98%, moss_text_encode 83%,
moss_init_latent 79%, moss_vae_decode 77%, SDXL vae_decode 45%, vae_encode 43%, denoise_base 40%, denoise_hires 26%,
text_encode / ltx_vae_decode / moss_hires_encode 0% ("no variant yet"). The per-hour trace rates are not readable
today: glucose restarted twelve times (the (c5e)/(c5f) builds), each restart resetting the daemon's counters, so the
snapshot differences go negative. No item closed; items 3, 4, 5, 8, 9, 11, 12 wait for a boot that stays up.
**(c5d) CLOSED for the 7,733 shape (5cc9b613, 12-21 09:18-11:10, 1,305 run lines):** 120 moss_vae_decode runs at 0
conflicts, the 7,733-shape conflict gone. Clean at 0 conflicts / 0 unplanned: every H3, anima, SDXL text/vae, rrdb,
gemma4, moss text/init/dit op. Left: moss_vae_decode 15 runs (below, (c5e)), ltx_image_encode 2 ((c5c)), denoise_base
1 (186 conflicts, `site 3479 aten::empty +7372800 meets site 3474 aten::empty_strided`, at sampler_steps 0 blocks 4
body 10; one run in 164: read when it recurs).
**(c5e) FOUND AND FIXED (capture 4, 12-21 11:16-11:19, logs/plan_traces_c5e, job 35705902's decode run trace):**
moss_vae_decode, 775-3,947 conflicts a run at every shape, first `site 10 aten::empty +512|1024 meets site 3 aten::mul
+(the latent's bytes), placed 5 before at body 0 op 4`. The run's FIRST allocation, a3932160 (the latent's size), took
`mp 3` -- the mul `z * s` in decoder_latent -- before the eps add and sqrt (512 each) the plan makes first; it was
never freed (the stage's input). Every conflicting run's DiT ran on the OTHER card (35705902: dit cuda1, decode cuda0):
StageBus::take copies the latent to the stage's card (copy_stage_tensor) inside the stage, under its cursor, and the
plan's trace holds the input as the harness's T 0 allocation, simulation 0, outside the cursor's (the decode serves
sim 1): the cursor matched the copy to the first same-size site. A same-card take makes no allocation: clean. FIX
(the one site where a stage input arrives: copy_stage_tensor, used by the bus's take and the input cache's re-copy):
`plan::StageInputScope` around the copy; the arena's region never matches an allocation inside one, counted `inputs`
(StageRunCounts, the run line, GET /plan offsets.run). Not da822025's withdrawn global scope (every host upload,
which excluded the traced `.to(meta)` uploads): no plan trace calls copy_stage_tensor -- the trace's input is the
harness's tensor (T 0), a site the cursor walks past as in a same-card run, where the take makes no allocation -- so
the copy has no counterpart in the program. Files: plan_offsets.hpp/.cpp, cuda_arena.cpp, http_server.cpp,
tensor_transfer.cpp. Expected: moss_vae_decode 0 conflicts in cross-card runs, `inputs` >= 1 (allocation calls: a
retried copy counts twice). (c5c) ltx_image_encode is NOT this class: its image arrives through fb::prepared_input
(stage_decomposers.cpp, the request's prepared image), traced by meta_input; read at its next run.
AUDIT (517beafa, sonnet): no CRITICAL/HIGH; Q1 verified (copy_stage_tensor's only callers: stage.cpp take,
stage_dag.cpp's input-cache re-copy; no trace calls either). MEDIUM F1 (the ltx_image_encode claim) and F2 (the
comment's "never a trace's allocation": the input site IS a program site; what holds is that the copy has no
counterpart): FIXED, wording above and in plan_offsets.hpp. LOW F3 (run_only_peak includes inputs' copies): the peak
is the pool's live bytes beside the region -- other threads' blocks were in it already -- now said in the field's
comment. LOW F4 (an input copy of the size of a pending measured placement's retry would be taken as that placement):
FIXED, the pool paths never shadow-place inside a StageInputScope. LOW F5 (inputs counts calls): documented. LOW F6
(a single-simulation program's input site, now walked past for a host-sourced bus input, might be matched by a later
same-size allocation): the same as every same-card run today; a reading names it if it occurs. NIT F7 (the class
between set_stage_cursor's comment and its hooks; field order): FIXED (c0a5217f).
AUDIT 2 (c0a5217f, sonnet): LOW F1/F2 -- the input copy still reset the cursor's retry state (the region path's
`unserved` / `shadow_pending` clears for another size, the pool paths' `unserved = 0`), so a pending retry could be
lost: FIXED, an input copy leaves the retry state untouched everywhere (`program` = the stage thread outside a scope
gates every reset; the pool paths skip both the placement and the `unserved` clear), and never carries an m-line.
AUDIT 3 (982d4a97, sonnet): LOW -- 982d4a97 cleared `trace_match` for every input, dropping a pending program
match's m-line: FIXED, the input leaves it, and the run trace's m-line writer (note_run_allocation_locked_) skips an
allocation inside a StageInputScope instead. Verified: non-input behaviour unchanged; no -Wshadow in the flags;
inputs never match, make or refuse a region.
AUDIT 4 (50a40fd2, sonnet): no new defect. LOW (pre-existing): a stage-thread allocation of a lifetime the region
branch never walks (not Transient/Workspace) routed to the pool could take a pending m-line: FIXED, the writer takes
`program` from its caller (a28f8859: the region-served span true, the pool paths a lifetime proxy). AUDIT 5
(a28f8859, sonnet): LOW -- the proxy missed a failed or retired region (the branch skipped, the flag still true):
FIXED, allocate records `walked` in the region branch itself (the program's allocation on the stage's thread, the
region live) and passes it to every writer call (7dc27648; the region-served span's literal `true` made `walked`
too, by audit 6's NIT, the same value there). AUDIT 6 (7dc27648, sonnet): no functional finding; NITs (the wording
"for its retry", the literal) FIXED. NIT (an input's pool block counted in run_only_live, not run_only): as documented
(the peak).
**(c5e) READING (7dc27648, glucose 11:39-11:54 local):** moss_vae_decode cross-card runs `inputs=1` at 0 conflicts
(10151 matched, as the same-card runs); every moss_vae_decode run clean; ltx_image_encode's two runs at 0 conflicts
(`inputs=1`: its image DOES arrive by the bus -- audit 1's F1 was wrong on that point; (c5c) cleared with it);
ltx_dit / ltx_vae_decode / denoise_base `inputs` 1-2 at 0; discards 0. NEW DEFECT, this fix's: gemma4_vision 5 runs
at 312 conflicts (`inputs=4`), first `site 7 aten::mm meets site 4 aten::sub, placed 1 before at body 0 op 4` --
its plan made its four inputs with fb::empty INSIDE the trace (gemma4_vision.cpp plan_vision_encode: program
allocations of the served simulation), which the run's host copies (job.cpp take_or_cached x4) had matched; excluded
now, the input sites were left to later same-size program allocations (audit 1's F6, live).
**(c5f) THE INPUT RULE, DESIGNED WHOLE (12-21 12:0x):** a plan's stage input is fb::meta_input's (ProgramSite::input,
stored with the variant); its run side is an input ARRIVING -- copy_stage_tensor (bus take, input-cache re-copy) and
fb::prepared_input's upload, both inside plan::StageInputScope. The cursor matches an arriving input to the
program's INPUT SITES ONLY (StageCursor::match(aligned, input): a program site is passed); with none of its size in
the cursor's simulation (the MOSS decode's inputs are simulation 0's) it is the pool's, not run-only. Every arrival
is counted `inputs`. The other direction -- a program allocation never taking an input site -- is the end state but
needs every run-side upload of a meta_input site inside a scope first: 187 transfer_prepared_tensor calls, of which
those whose trace hands a meta_input phantom (SDXL's inpaint mask_proc at pipeline.cpp:1239/1319, the trace's
traced_request carrying sdxl_resource_plan.cpp:932's meta_input; LTX prompt tensors; H3 plan_input consumers) are
the sweep's. So a program allocation may still take an input site, and each such match is COUNTED
(`unscoped_inputs`, the run line and GET /plan offsets.run): the readings list the sites, the sweep converts them
(fb::prepared_input where the trace builds the input itself, a scope where the request carries the phantom), then
the rule closes both ways. gemma4_vision's plan declares its inputs with fb::meta_input from the job's prepared
tensors (embedder_resource_plan takes them; plan_vision_encode(..., job)). Reverted from (c5e): the arena's
input-exclusion branch and the pool paths' input special cases (an arriving input is walked like any allocation of
the stage's thread; its match is the input site's). Files: plan_offsets.hpp/.cpp, cuda_arena.cpp/.hpp,
http_server.cpp, plan_access.cpp (prepared_input's scope), gemma4_vision.cpp/.hpp, embedder_kind.cpp/.hpp, job.cpp.
Expected: gemma4_vision 0 conflicts, `inputs=4`, matched as before (c5e); moss_vae_decode cross-card 0;
`unscoped_inputs` > 0 on SDXL inpaint and wherever else the sweep owes.
AUDIT (2ade9cae, sonnet): MEDIUM -- `unscoped_inputs` missed a program allocation taking an input site kept to the
stage's end (match() returned before recording the site; inputs held for the whole trace are the usual case, all four
of gemma4's): FIXED, match() records `last_match_input` on both outcomes and the arena counts both. LOW -- an input
matched to a to_end site was counted run_only: FIXED, an arriving input is never run-only. LOW -- an input's match
passed program sites to reach its input site (a trace making a meta_input mid-program, LTX's meta_guide after its
context): FIXED, a program site before it ends the search (the input the pool's; the cursor never carried over the
program's allocations). LOW -- SDXL hires's prepared_input of a host latent (pipeline.cpp:2257: run only when the
latent is not on the card; the trace's latent is) now arrives scoped and finds no input site: the pool's, `inputs`,
more correct than its old accidental program match; read in the SDXL hires readings. NITs: job.cpp checks all four
inputs defined (the embedder's duplicate check removed; `.at`), embedder_kind.hpp includes <vector>, the `inputs`
comment says arrivals (calls) -- FIXED.
AUDIT 2 (21ef61f9, sonnet): LOW -- an input's retry (the pool refused, the ladder retried) was counted run_only:
FIXED (the retry branch keeps `arrived`). LOW -- `unscoped_inputs` counted before a put-back (a kernel workspace on
an input site): FIXED, taken back when the match is put back. NIT -- last_match_input_ never reset: FIXED (reset at
match()'s start and by unmatch()). LOW (by design) -- an input meeting a program site first is the pool's: H3 text's
per-piece uploads land on their sites only when the run made the trace's allocations before them; read in the H3
reading (`inputs` against matched, skipped). NIT -- embedder_resource_plan's `.at` throws out_of_range where its only
caller (job.cpp) already checks four defined inputs: accepted. job.cpp's two pre-existing lines over 120: FIXED.
AUDIT 3 (3e7702d6, sonnet): no MEDIUM+. LOW -- the retry test was the size alone, so an input and a program
allocation of one size could take each other's pending retry (the old rule's, an interleave around a pool refusal):
FIXED, the region records the pending match's kind (`unserved_input`, also by a refused region-making) and a retry is
the same size AND kind; a refused region-making by an input is not run-only. NITs: `unscoped_inputs` stays counted
on a conflict (the cursor past the input site) and is taken back only by a put-back -- said in the comment; the
`last_match_input` comment names its resets -- FIXED.
AUDIT 4 (b356f948, sonnet): no MEDIUM+. LOW (unserved_input left stale where `unserved` is cleared) and LOW (a
zero-byte request taken for a retry): both unreachable -- the flag is read only with a non-zero `unserved`, and
Arena::allocate returns at its top for zero bytes -- stated in the field's comment. NIT (the field comment said "same
size" only): FIXED. NIT (no unit test of an input and a program allocation interleaved around a refusal): the
arena's region branch has no unit harness (it needs a live VMM pool); the readings' counters are its check.
**(c5f) READING (b356f948, glucose 12:11-12:22 local, 175 stage runs): EVERY OP AT 0 CONFLICTS, 0 unplanned,
0 discards.** gemma4_vision 4 runs matched 1,149, `inputs=4`, 0 conflicts (was 312 on 7dc27648); moss_vae_decode's
cross-card run (`inputs=1`, matched 71,645) 0; ltx_image_encode `inputs=1` 0; moss_dit_sample_hires / moss_init_latent
/ SDXL vae_decode inputs matched or the pool's, 0. h3_text_encode `inputs=8` (its prepared_input uploads), run_only
1,126 = skipped 1,126: the (c7') simulation-0 class, unchanged. `unscoped_inputs` > 0: h3_image_encode 1 (2 runs) and
SDXL vae_encode 1 (1 of 6 runs) -- the sweep's first two sites. (c5e) and (c5f) CLOSED but for the sweep below.
- [ ] **(c5f) SWEEP:** every op with `unscoped_inputs` > 0 in a reading: its upload site to fb::prepared_input or a
  StageInputScope; then StageCursor::match never gives a program allocation an input site.
  SWEEP 1 (12-21 12:3x): `fb::arriving_input(host, device)` (plan_access): the run side of an input whose plan
  builds its phantom elsewhere -- the upload, in the input's own dtype, inside a StageInputScope; fb::prepared_input's
  run side is it (one path). Sites: (a) h3_image_encode (minimax_h3_pipeline.cpp stage_image_encode): keyframes and
  references uploaded plainly, and each noise CAST ON THE HOST then uploaded, where the plan (h3_resource_plan.cpp
  388-397) makes plan_input(noise) then `.to(row dtype)` on the card -- the run's one allocation took the input site
  of the cast's size: now each arrives (arriving_input) and the noise is cast on the card, as traced. (b) SDXL
  vae_encode (pipeline.cpp initial_vae_encode_only): `encode_image.to(inference dtype)` on the host, then uploaded,
  where the plan makes meta_input(source).to(inference dtype) -- now the prepared pixels arrive and the card casts,
  the plan and the run the same program. Expected: unscoped_inputs 0 on both ops.
  AUDIT (5476f190, sonnet): no MEDIUM+. LOW -- the doc's "fp32 upload, ~6 MiB more" was WRONG: encode_image is
  prepared in the inference dtype already (prepare_sdxl_inpaint_host's `.to(dtype)`, prepared_sdxl_model.cpp:120),
  so both casts are no-ops and the upload is unchanged -- CORRECTED here; likewise H3's noise is fp32 (h3_randn) cast
  to fp32. What fixes both sites is the arrival's scope; the card-side cast keeps the run the plan's program where
  the dtypes ever differ (round-to-nearest-even on CPU and CUDA alike, no numeric change). NIT (arriving_input has no
  defined() guard): transfer_prepared_tensor returns {} for an undefined source, every caller passes a defined
  tensor: accepted. SWEEP 2: train_stages.cpp's SDXL training encode (the same plan, sdxl_vae_resource_plans with
  source_prepared_pixels) uploads each image with fb::arriving_input, as initial_vae_encode_only.
  READING (5476f190, glucose 12:29-13:12 local, 479 stage runs, 31 ops): 0 conflicts in every run; `unscoped_inputs`
  0 in every op (h3_image_encode `inputs=2`, SDXL vae_decode/denoise_hires and the MOSS ops' arrivals matched or the
  pool's); 0 discards. One denoise_base run with 20 unplanned (9h''' put-backs: kernel workspaces the trace does not
  make) -- read below as its own item. NEXT for the sweep: a full day of readings across every op (anima, LoRA
  training, the LLM card's ops did not run in this window) at `unscoped_inputs` 0, then StageCursor::match closes the
  other direction (a program allocation never takes an input site) and the counter becomes a defect alarm.
**READING (40fc6ab6, glucose 14:19-14:49 local, 592 stage runs, 29 ops -- anima's three among them): 0 conflicts,
0 unplanned, 0 unscoped_inputs in every run; 0 discards.** (c5g) did not recur (32 denoise_base runs). Glucose stays
on this build from here: P3's settling window (items 3, 4, 5, 8, 9, 11, 12) starts 14:19.
  READING 12-24 15:xx (a day of glucose logs, 12,346 stage runs, 32 ops): unscoped_inputs 0 on every op but
  h3_dit_sample, 4 of 89 runs (12-23 19:22, 19:56; 12-24 05:19, 05:35), all shadow, and every one of its 89 runs
  inputs=0 -- its stage inputs are already on the card (handed over from the stage before), so no arrival happens
  and the plan's input sites stay unclaimed (skipped=2); in 4 runs a program allocation of an input site's size
  TOOK that site (StageCursor::match let a program allocation match any site). Not a missed upload site: the
  sweep's uploads are complete. STEP 2 (this commit), the other direction the sweep named: a program allocation
  never takes an input site -- it passes it (match: `!input && site.input` -> passed; the loop-stop scan counts
  each kind against its own kind's sites), and a pass at the input site's own size sets last_passed_input, which
  the arena counts as unscoped_inputs: the counter is now the defect alarm the design meant (an upload outside its
  StageInputScope makes a program allocation of the input's size), and its class is its own site's (a program
  instance), no longer Input. To read: unscoped_inputs 0 on h3_dit_sample (its input sites passed, never taken),
  then (c5f) closes.
  AUDIT 1 (6a2a2f0f): two medium. (a) The alarm still fired on h3_dit_sample: a same-size pass set it even when the
  allocation then matched its own program site (legitimate: the program's allocation beside an unclaimed input
  site) -- the four runs would have stayed flagged; (b) the real unscoped upload (a program allocation of the
  input's size with NO program site of that size) passed the input site and fell to run-only uncounted: the alarm
  silent on the defect it exists for. FIXED (this commit): the alarm counts a pass with no program site matched
  after it, in match()'s nullopt branch (the allocation run-only and the proof a miss: the sweep's defect, never
  absorbed into an input site as before); a matched program allocation beside an input site counts nothing.
  LOW fixed: a passed input site spends no window (unscanned); the header comment says a program allocation never
  takes an input site; last_match_input() (no reader left) removed. Verified by the audit: no served-verdict
  change from skipped input sites (skipped feeds reports only); the perfect walk matches input sites as inputs (0
  skipped); a late input after a pass lands as input_copy_bytes, as before.
  AUDIT 2 (f2a6917c): no medium or high. LOW (a re-entered allocation counted twice): the run-only path marks
  r.unserved, so a retry takes the retry branch, which never matches again -- said at the count. LOW (passed input
  sites unbounded per call): bounded by the body and the own loop, as the uncounted non-Alloc ops already were --
  accepted. NITs fixed: the blank line; the window comments name the input sites passed uncounted. (Comments only:
  the build in flight carries the same code.)
  PERFECT WALK (f2a6917c's build, over the live store b4eb862d): 152 walks, 11,964,687 allocations, 0 cursor defects,
  0 walks with no allocation. DEPLOYED 12-24 15:48:50 on glucose (build id 047b3f8b3a005c9d, MainPID 155082) (the comment-only f5ae3150 / 11223ada after it change no
  code). To read: unscoped_inputs 0 on h3_dit_sample and every op, then (c5f) closes.
- [x] **(c5h) SDXL training latent cache walked one image of N (found by the audit of 05512725; WRITTEN 12-21 13:2x,
  built with the next build):** its plan traced ONE encode (sdxl_vae_resource_plans, source_prepared_pixels), its run
  encoded every image of the bucket and each flipped copy in a plain loop: the cursor walked the first encode on the
  plan and every later one off its end (run-only, or a stale tail match). FIX, the plan system's own loop mechanism:
  sdxl_vae_resource_plans takes `repeat` (a loop name; keyed `repeated_<name>`): the encode, its meta_input with it,
  traced as fb::plan_repeat(name, 1)'s one pass; the stage runs its encodes -- each uncached image, then its flipped
  copy -- as fb::plan_repeat("train_cache_encodes", N)'s passes, which the cursor folds onto the planned pass
  (planned_pass: one planned pass, every run pass on it). Each pass reads its image's pixels from the run (released
  after the image's last pass, as before: never all held). Peak unchanged: a pass frees all but its latent, which it
  downloads. Expected at a LoRA training job's cache: matched about N x one encode's, run_only one encode's few,
  `inputs` N, 0 conflicts.
  AUDIT (728f0edb, sonnet): no HIGH; equivalence with the old loop verified (skips, flips, validation, progress,
  exceptions, N == 0; plan_repeat in a run is the body plus the cursor hooks; a count-1 loop compiles exact and
  planned_pass folds every pass onto pass 0). LOW -- a wholly cached bucket no longer checked a cancel: FIXED (one
  check before the list). LOW -- every non-repeating SDXL VAE key gained a `repeated_` false flag: FIXED (keyed only
  when set). LOW (PLAUSIBLE) -- the encode's tile loops now nest one level down (replay records their transitions):
  the training cache's plan_ms read at its next reading. NIT (truncated comment): FIXED.
- [x] **(c5g) denoise_base unplanned 20 (5476f190, one run in 26):** (CLOSED 12-24 15:4x: 1,065 denoise_base runs over the day, unplanned 0, conflicts 0) kernel workspaces put back by 9h''' -- an
  allocation the trace never makes (as the reductions were before 1eb676fd); read the run's first unplanned
  (first_unplanned in its run line) and give the plan that kernel's workspace.
  First reading: `site 4825 aten::mul +49152 meets site 4824 aten::empty +512, placed 1 before at pass 0 body 1 op
  91; at sampler_steps 0/20->0 body 1 next op 92` -- once per step, 20 in 20 steps: a 49,152-byte allocation the run
  makes right after a 512-byte empty that the trace does not. CAPTURE 5 (12-21 13:15-14:15, one boot with
  plan_trace_dir, 05512725): no denoise_base run repeated it in the hour (the feature that makes it is rare); traces
  deleted (326 MB, disk at 95%). Open: read when it recurs (the boot after 40fc6ab6 counts it), then capture again.
NIT F3 (the peak counts inputs, run_only does not): as documented.

## TASK LIST: every task required to complete the current work (the ONE list)

Rules for this list (owner, 2026-12-16):
- "You keep ONE design plan file with ALL tasks required to complete the current work." This file is it.
  No side files: every task, finding and discovery is here.
- "_THE_ design file, the one you originally wrote before starting work, and each item you've completed must
  be crossed off and each new discovery must be added when you find it." A task is crossed off (`- [x]`
  with ~~text~~ and the commit) the moment it is done; a discovery is added here the moment it is made.
- "Do not leave open items. If you find an issue or bug, stop everything and fix ALL issues before the next
  build and tests." "Tests running while bugs exist are wasted." No build and no test while an unchecked
  bug item exists.
- "And do not bypass or work around issues; you must always be working FORWARD to the best possible
  design." "You have to be building the PERFECT and BEST version of this." A degradation (exact-only, a
  discarded template, a fallback) is a defect to fix, never "safe" or "accepted".
- "EVEN IF you find issues that are not related, they go into the same design file and get fixed
  immediately." Unrelated bugs (other subsystems, the bot, other hosts in scope) go in section E below and
  are fixed in the same pass; nothing is set aside as "out of scope" of this list.
- "Do extensive web research and look at the bleeding edge of science to solve each problem or decision
  that arises, even minor ones." Every item below records the research (sources cited in Sources) before
  its fix is chosen.
- "They need to be targetted tests." Each fix is tested by a targeted set (tools/testset/target_*.ini); the
  full canonical set runs only at milestones.
- The design includes searching every bit of code for duplication and correcting it: each fix first finds
  every other site of its pattern and converts all of them, reusing the existing mechanism.

### Done today (crossed off)
- [x] ~~SDXL VAE tile=0 template discards: scale-factor upsample traced as a constant; fb::interpolate with
  {2H, 2W} Dims at every model-forward site (SDXL VAE, Flux2 x2, LTX TAE)~~ 8d38d78b; audited; targeted test
  target_sdxl_vae.ini 12/12, no discards.
- [x] ~~SDXL VAE decode tile=0 at 1024x680 workspace_reuse_bytes mismatch (Build progress (e))~~ same root
  cause as the constant upsample; target_sdxl_vae.ini includes 1024x680: no discard.
- [x] ~~Upscaler plan builds 17-31 s (plan_tile_groups kept the whole last row)~~ d1560aa8.
- [x] ~~PlanBook, detached composite builds, R4 replay diagnosis, audits' findings~~ (Build progress below).

### The plan-system build
- [x] **P1** Every site of §0 onto plan_stage with a typed PlanKey, in §11's order (H3, SDXL, LTX,
  MOSS/Anima, standalone models, training on the exact tier), each family's model code onto Dim as it moves.
  Includes the SDXL cohort composite (D4): its members' request values become symbols, so a member set of
  the same width reads the template instead of moving faster than its build.
  DONE (12-17): P1a-P1h all checked off; every family plans through plan_stage (rounds 19-28).
  STATUS READ FROM THE CODE (12-17): every family already calls plan_stage. ResourcePlanCache, the per-attempt
  cache, prewarm_h3_dit_resource_plan, plan_cache_store.hpp and compute_tile_starts are gone (grep: no
  occurrence). The Build progress line "NEXT: every site of §0 onto plan_stage" is stale. What P1 still owes:
  - [x] **P1a** FLEET COMPILERS (read 12-17, owner: the whole fleet must support a choice): glucose and sucrose
    GCC 16.1, maltose and the LLM VM GCC 16.2, carbohydrate GCC 15.3. C++26 reflection (P2996, GCC 16.1
    -std=c++26 -freflection, experimental: gcc.gnu.org PR120775, isocpp.org GCC 16.1 notes) is therefore NOT
    usable: carbohydrate's GCC 15 lacks it. The registry's completeness check uses the C++20 aggregate field
    count (Boost.PFR's technique, boost.org boost_pfr/how_it_works.html: initialise the aggregate from N
    values convertible to anything; the largest N that compiles is the field count), which GCC 15 and 16 both
    support.
    WRITTEN (next commit): include/foxburrow/aggregate_fields.hpp (the count; verified on GCC 16.1 here and
    GCC 15.3 on carbohydrate with a standalone struct, and on the real GenerateParams: 70 fields, matching
    its 70 declarations). FB_GENERATE_PARAMS_PLAN (stage_resource_plan.cpp) classes all 70 in the struct's
    order as Key (typed by its C++ type), Size (keyed when `sizes`, else whether set) or Irrelevant (reason
    beside it); static_asserts: every entry names a field (r.name compiles), no name twice, entries ==
    aggregate_fields<GenerateParams>. key_generate_request is generated from it (the hand list is gone). The
    classes preserve today's keyed set exactly (no plan's key loses a field). DEVIATION from §5.6's text,
    decided: (1) the struct keeps its declarations and long comments, the registry is a separate list proven
    complete (one list would force the comments into macro continuation lines); (2) no per-read accessor
    asserts: a field is Irrelevant only when NO family's plan reads it (the families key what the prepared
    bundle selects), so there is no per-family irrelevance to police; per-family narrowing (a field keyed only
    for the families that read it) is the later refinement, with R4's periodic verification catching a read
    of an unkeyed field.
    The GenerateParams registry (§5.6): FB_GENERATE_PARAMS X-macro, each field a key field, a
    symbol, or irrelevant (with its reason); key_generate_request (a hand list, stage_resource_plan.cpp) is
    generated from it; accessors assert a read field's class per family. Not started (grep: no
    FB_GENERATE_PARAMS).
  - [x] **P1b** SDXL's non-plain requests are keyed by a digest of their text (sdxl_resource_plan.cpp
    `key.digest("request")`) on the exact tier: their structure becomes typed fields and the request is
    templated. FINDING (12-17, read from sdxl_denoise_is_plain): "non-plain" is far wider than the advanced
    prompts. It is ANY request with a LoRA (resolved_loras non-empty), a source image or mask (img2img,
    inpaint), an end image, a variation seed (subseed_strength), or regional/scheduled/composable prompts.
    Most prod SDXL traffic carries LoRAs, so most SDXL denoise plans are exact-tier traces keyed by prompt
    text: a template's main payoff is missing for the commonest job. Each cause is its own sub-step:
    (i) LoRAs: the layouts of the stack (plan::key_loras), never contents, and how the forward applies them
    (bake vs at-output factors); (ii) img2img/inpaint: the init latent and mask_proc at the latent's sizes
    (fb::prepared_input), the box as symbols (shared with B7); (iii) variation: a structure flag;
    (iv) advanced prompts: typed counts (regions, schedule switch steps, composable terms).
    WRITTEN (next commit), each cause read in the code first:
    (i) LoRAs: the premise was WRONG. An SDXL stack is always baked before the denoise (sdxl_generate_impl
    throws "SDXL LoRA stack was not baked" otherwise, pipeline.cpp:721), the dispatcher clears resolved_loras
    for a baked model (dispatcher.cpp:1935), and the planner's request takes them from the prepared host
    (params_copy_for), so LoRA jobs were already plain; the baked UNet's layout is the keyed one. The
    resolved_loras clause was dead and is removed.
    (ii) img2img/inpaint: the init latent is the stage input (its sizes were already declared); the mask
    (mask_proc, [1,1,H,W] at the request canvas, pipeline.cpp prepare_inpaint) enters the trace through
    fb::meta_input at its own declared symbols, in a copy of the prepared pixels (transfer_prepared_tensor
    returns a Meta tensor as is). Keyed: init image/mask presence, denoising strength (the truncated
    schedule), fill mode (mode 2's noise), soft inpainting, whether the pass reads the mask (base: an active
    mask; hires resume: any mask).
    (iii) variation: a key flag; build_init_noise_for draws at the latent's Dims; slerp_noise's ops are
    elementwise and reductions (acos's rule added to the transparent list; on Meta it takes the larger
    slerp branch: conservative).
    (iv) advanced prompts: key_sdxl_prompt_structure re-runs the impl's parsers and keys the structure only:
    regional (mode, region count, per-region negatives, base layer chunks, each region's rectangle and
    chunks), else each composable term's weight and its base and hires schedules (entries' end steps and
    chunks), the negative's schedules, the padding text's chunks.
    end_image: no SDXL code reads it. So EVERY SDXL denoise is templated; the text-digest exact path is
    deleted. sdxl_denoise_is_plain remains only as the picture ceiling's "lightest request" test.
    DUPLICATION FOUND AND CONVERTED (same pass): the SdxlTuning completeness check was a hand-written
    aggregate count (AnyField/BraceInitialisable): now aggregate_fields<SdxlTuning> == 12. key_schedule
    (Anima/MOSS) moved to stage_resource_plan.{hpp,cpp} and the SDXL structure key uses it. The region
    rectangles are NOT keyed: build_region_masks (regional.cpp, shared by SDXL and Anima) compares rows and
    columns to the bounds inside a latent-sized mask, so no allocation follows a rectangle (the Anima key's
    own reasoning).
    AUDIT 3 (12-17, Sonnet, 9c739071 def595d2 a65dcc2a 470a3c73), all fixed or answered:
    - HIGH regional_mode unkeyed (latent: a forward per region + composite; attn: one forward): keyed
      as prompt.regional_latent beside the region count (the impl's own test, pipeline.cpp:867).
    - MEDIUM H_latent.value() in the inpaint log line pinned every inpaint template to one size: the log
      prints fb::sizes_text. MEDIUM the hires block's plain H_lat_hr/W_lat_hr (mask interpolate, regional
      masks): now x_hr's own Dims.
    - LOW-MEDIUM C2 would refuse the mask's own symbols (the interpolate rule reads only the output's).
      Design: the base pass's mask is at the stage's canvas, so it enters at the width/height symbols (no
      new symbols); the hires pass's is at the BASE canvas, which no hires symbol is a formula of
      (hires_ratio_size rounds to 64), so its two sizes are key counts. fb::meta_input checks both.
    - LOW the Irrelevant class's comment overstated its reach: reworded (Anima/MOSS key what it selects
      from their prepared inputs; H3, LTX, SDXL key their own requests).
    - LOW key names changed: old plan-store entries simply never match (no format bump needed).
    - LOW text_embed once scaling: correct as written (each repeated forward re-runs its whole traced
      plan; the embedder has no once-work).
    - NIT missing-text sentinel: -1 everywhere. NIT CMake: FATAL_ERROR when CUB_VERSION is not found.
  - [x] **P1c** SDXL CLIP (sdxl_resource_plan.cpp:602) is a hand-written ResourceLiveness simulation on the
    exact tier: moved onto the traced encoder on Dims, templated (chunks per prompt C a symbol, §7).
    WRITTEN 12-17 (f875c00e groundwork, next commit the plan): the plan traces the stage's own code,
    encode_prepared_prompt (exported to sdxl_pipeline.hpp), over shape-only CLIP-L/CLIP-G modules bound to
    the prepared masters by the loader's restore_module_from_host (make_sdxl_clip_shape; a master that does
    not match its module throws). Weights: the restore's live bytes (resident), resident_module_bytes on
    Meta (upload), per-layer module_layout/upload for the streamed alternatives (a chunk streams CLIP-L
    layers 0..10 and all 32 CLIP-G layers: forward(return_layer = -2)). The finite check moved INTO
    encode_prepared_prompt (its flag traced; the kernel and read skipped on Meta). apply_emphasis on Meta
    runs every device op and reads no value (the rescale branch: the larger). ClipStorageTrace (≈200 lines)
    deleted.
    DEVIATION, decided: the chunk count stays a key count, not a symbol. The encode is a host loop over
    chunks, and each chunk's override and token-row flags are already per-chunk key entries (they pick
    code: the override tensors, the row-sum readback), so a symbolic C could never vary under one key.
    The template has no symbol; it is reused across all texts of one structure (the key never holds text).
    DUPLICATION converted in the same pass: Weights::bytes_under(prefix) replaces four hand loops (MOSS
    master_bytes deleted, MOSS streamed DiT, Anima blocks, SDXL UNet upload).
    AUDIT 4 (12-17, Sonnet, f875c00e 0656e36f 9fe593c8), fixed or answered:
    - HIGH finish_trace marks a trace's plan complete (plan_access.cpp finish_body), and the CLIP plan set
      `complete` (baked or no stack) BEFORE it: an unbaked stack's plan read complete. Now set on the draft
      after the finish; the P1d Qwen3 planner had the same order and is fixed the same way. (Anima's
      component_drafts is right: it repoints `plan` at the draft after the finish.)
    - LOW graph_pool unset on the CLIP request (its trace scope pools): set, and on the Qwen3 text request.
      shared_model_plans (bgremover, gemma4 vision, the embedder) has the same gap; its callers open their
      own (512, pooled) scope, so no number differs: noted, not changed.
    - LOW work figures: LayerNorm and elementwise ops count only what the trace's rules count, as for every
      traced plan (the hand port's explicit counts are gone): consistent across families, accepted.
    - LOW the hires mask's keyed sizes split templates per base canvas: by design (above).
    - NIT the x_hr comment overstated its check: reworded. NIT the CLIP shapes were built twice: once now
      (weights from module_layout, the loader's per-tensor aligned storage); the shadowing name renamed.
    AUDIT 5 (12-17, Sonnet, 389bfc52 at 5d463838), fixed or answered:
    - HIGH Anima's denoise stage still named the deleted SingleCond (would not compile): a local PromptCond.
    - LOW text_embed's row index was torch::arange(ids.size(0)): a constant in a template, under-counted past
      64 rows; now fb::arange(fb::dim(ids, 0)), the batch symbol.
    - LOW the embedder's shape model was built and restored twice per trace: once now (weights measured in
      its own scope, then the same model traced), as gemma4 vision does.
    - LOW request alignment/graph_pool: one convention now (the header says it): a request's body-0 scope
      matches its family's own scopes (512, pooled); shared_model_plans sets it like every other family.
    - NIT the tile set is every power of two below the longest prompt (up to ~10 traces of the encoder on
      Meta per key, once per template; the finish prunes those that save nothing). Accepted: a trace-time
      early stop would bake the first job's numbers into a set the key must fix.
  - [x] **P1d** MOSS/Anima text (image_family_resource_plan.cpp:460) is replayed by ResourceLiveness on the
    exact tier: onto the traced Qwen3/T5 encoders (Qwen3 is on Dims already), templated (tokens a symbol).
    RESEARCH (12-17, read in the code): the replay is text_plans (image_family_resource_plan.cpp), serving
    Anima, Z-Image and Flux2 (MOSS's text stage is already a Meta replay of MossPipeline). Z-Image and Flux2
    are denied on every burrow card that lists capabilities (glucose, sucrose, maltose; carbohydrate and the
    LLM VM have no such models) and their DiT plans are still the "image-family-operator-migration"
    placeholder, but their text stage is planned here and must stay correct. All three run one Qwen3Model:
    Anima norm(encode_penultimate) per prompt packed into [1, ΣQ, 1024] plus the T5 ids/weights
    (stage_text_encode), Z-Image encode_penultimate, Flux2 encode_concat_layers at its three layers (the
    hand port duplicated {8, 17, 26}). On Meta the attention use reads the query tile from the planning
    scope's plan (attention_plan.cpp managed_attention). The old blocker (§ DECIDED 12-16: which tiled
    alternatives exist depended on the untiled plan's numbers, and the tile list on the token count) is
    answered structurally:
    DESIGN: (a) the trace runs the real module code over make_diffusion_qwen3_shape with the prepared LoRA
    factors attached on Meta (under the pauses); Anima's packing becomes AnimaPipeline::encode_text, called
    by stage_text_encode (plain sizes) and the plan (AnimaStageSizes' prompt symbols, ids entering through
    fb::prepared_input); Flux2's layers one exported constant. (b) Templated: Anima's per-prompt Qwen3 and
    T5 counts and Z-Image's token count are symbols (PlanRequest::size: 0/1 stay key counts); Flux2's 512
    a key count. (c) Query tiles: powers of two below the longest prompt, 2^j for j < bit_width(longest-1),
    with that bit width a key count (every job in the bucket has every tile below its longest prompt).
    (d) The prune (a tiled alternative kept only when its workspace is under the untiled one's) runs in the
    request's finish, on the evaluated plans of a template and a trace alike. (e) Weights: text_storage (the
    file's tensors at the load's representation) unchanged; factors' device bytes and uploads as before.
    [x] WRITTEN 12-17 as designed. Also, found in the same pass: the text embedder ran the SAME Qwen3Model
    (text_embed: norm(encode_penultimate) + gather + normalise) through the same hand simulation, with a
    hand formula for its INT8 linears' temporaries. It now traces text_embed itself over shape_model bound to
    the master (int8_convrot_linear allocates its temporaries on Meta at Dims, so the formula is deleted).
    plan_qwen3_text_forward and its TextTrace had no user left: deleted; what remains (Qwen3Geometry,
    diffusion_qwen3_geometry) is qwen3_geometry.{hpp,cpp}. attach_prepared_lora gained a Meta destination
    (the factors' shapes, so the traced forward runs their operators). Owner 12-17: Z-Image and Flux2 are
    glossed over (they share the traced planner through their one encoder call; no targeted tests).
  - [x] **P1e** LTX text encode (ltx_resource_plan.cpp:284 default) is exact: templated with the context
    tokens T a symbol (§7). FOUND DONE (12-17 read): 8d1f3b8a templated it (Gemma 3 on Dims, one
    encode_context for the stage and its plan, each prompt's padded length and real-token count symbols).
  - [x] **P1f** Content digests where a layout belongs: shared_model_plans keys `digest("model")` (the
    prepared model's content key); the image family keys LoRA factor, master and merge digests. A plan
    depends on layouts, never contents (§5.6): each becomes a layout hash; contents stay only in the
    per-job finish (component keys). Training keeps its per-stage digest (exact tier, §7).
    RESEARCH (12-17, every digest in a plan key, read): (1) shared_model_plans digest("model") (bgremover,
    gemma4 vision, text embedder): every builder restores its module from the model's master and nothing
    else, and the components are already attached in finish. (2) The diffusion text planner and the
    Anima/MOSS image plans: key_content (layout + content tag) of primary/text encoder/VAE/distill, digests
    of the LoRA factors, the Anima DiT and MOSS text/DiT masters, the resolved stack signature, the MOSS
    merge plan, and key_reference's label digest. They exist because those traces write CONTENT-derived
    component keys (component_representation_hash of a payload) into the cached plans' retained_components.
    (3) train_stages' per-stage and SDXL commitment digests: training, exact tier by design (§7), kept.
    DESIGN: components leave the cached plans. Each family has one function that names a plan's components
    from the job's prepared contents and the plan's structural fields (which components the op holds,
    streamed, prefetch depth, the VAE-streamed variant): called by the request's finish (and by the
    training-side callers that take drafts directly). Then each key holds layouts: the master's
    (plan::layout_of(Weights)), the LoRA factors' (a new layout_of: each record's module, kind, tensor
    sizes and dtypes, row offset and size; its scale is content), the MOSS merge as whether this stage
    merges plus the merge plan's device bytes (a number the trace adds, keyed as a count), and a baked
    DiT master as its role. key_reference's label and the stack signature leave the key (they only named
    components).
    DONE (12-17, written, unbuilt): shared_model_plans keys plan::layout_of(ModelBase::plan_master()) (the
    tagger's op names its architecture, whose head split and convolutions the layout does not fix);
    plan::layout_of(PreparedLoraFactors) (records' modules, kinds, rows, whether scaled, tensor sizes and
    dtypes, device bytes); the diffusion text planner, Anima and MOSS name components in finish
    (AnimaPipeline::stage_components/plan_components; MossPipeline::dit_selection/plan_components and one
    MossRoles op classifier for planner and components; component_plans, the training path, attaches them
    too); keys hold key_source layouts, master layouts (one snapshot each, shared by key and finish), factor
    layouts, the MOSS baked-master and merging flags and merge bytes. key_content stays for training's per-stage keys only (exact tier).
    Not keyed (checked): the Anima replay's dit_lora_sig and MOSS's dit_payload_held are held-identity
    markers that make the replay's loaders take the held path, the same for every stack.
    AUDIT 6 (12-17, Sonnet, 5d463838 daeb19b4 3f3a66d1): MEDIUM factors' layout lacked whether a record is
    scaled (a temporary): added. LOW the tagger trace reads per-architecture constants: architecture in op.
    LOW plan_master throws for a non-Model<> (explicit, all callers are Model<>). LOW body-0 alignment now 512
    (upscaler's input allocates there; the finish reads the inner scope: no number changes). NITs: CLIP
    comment says slot size; weight_sizes matches add(Weights).
    H3, LTX and SDXL checked: their components were already named in finish, and their keys hold no content
    digest. P1f complete (81f77fca).
    AUDIT 7 (12-17, Sonnet, 81f77fca), fixed: HIGH component_drafts' `stage` was unused (warnings are errors):
    it now takes the key's DiT snapshot in its place. LOW the traces took their own snapshots: MOSS has one
    MossPipeline::Masters (text master and DiT, MossRoles) for key, trace, components and owners; Anima's
    trace takes the key's DiT snapshot (resource_plans' `dit`). NIT the replay scope no longer shadows it.
    Equivalence of every component key, key completeness and the training path: verified by the audit.
  - [x] **P1g** The exact-only paths B1-B15 (section B). (B1-B17 done, section B.)
  - [x] **P1h** The SDXL cohort composite's members as symbols (D4).
    RESEARCH (12-17, read): SdxlDenoiseComposite::resource_plans (stage_decomposers.cpp) plans the cohort as
    its FIRST member's single-job plan at batch_width, traced through sdxl_generate_impl's
    metadata_batch_width emulation (execution_batch: repeats of one member's conditioning and latent), keyed
    by that member's per-job fields. The cohort runs another code path, SDXLPipeline::generate_base_batch_
    no_decode / generate_hires_batch_no_decode (pipeline.cpp), plain torch on raw sizes. Fields the key holds
    that members of one valid cohort need not share (sdxl_denoise_fusion_candidate / _structure_matches /
    padded chunks): same_prompt, the prompt count, each side's chunk count and encoded tensor sizes (the
    fusion rule fixes only the padded max). So the key moves with whichever member leads (D4), and the plan
    is not the trace of the code that runs (the single path pads on the card; the fused path pads on the
    host and sends one [B, 77c, 2048] per side). DUPLICATION: the two fused functions repeat the member
    checks, the conditioning batch, the EulerA loop and the result checks (~150 lines each).
    DESIGN: (1) one fused EulerA batch function for both passes (the pass supplies its sigmas, its initial
    rows and its added-cond sizes), on Dims and Meta-capable: the latent sides are Dims (the base pass's from
    the plan's symbols, the hires pass's from its pre-noise latents), conditioning hydrated by
    fb::prepared_input, the UNet a metadata module on Meta (no residency, no handle release, no NaN read).
    (2) sdxl_cohort_resource_plans: its own key, cohort structure only (UNet layout, dtype, tuning, live
    flags, resolved prediction and zSNR, scheduler, the pass's steps/strength/upscale, the width as a count,
    the padded chunk count as a count, the canvas as symbols; hires: the latent input's sides), its trace the
    fused function on Meta over the cohort's members; resident only (the fused path refuses a streamed UNet).
    (3) the single planner's UNet alternatives (weights, FP8 expansion, query-tile pair and its dominance
    test) factored into one helper both planners use. (4) Deleted: metadata_batch_width/execution_batch in
    sdxl_generate_impl and sdxl_denoise_metadata_forward, and sdxl_denoise_resource_plans' batch_width.
    WRITTEN (12-17, unbuilt): SDXLPipeline::generate_batch_no_decode (one fused function, both passes; the
    two old ones deleted; on Meta: the metadata UNet, no residency, handle release or NaN read; conditioning
    via fb::prepared_input; the latent sides Dims; the claimed hires latent converted where it lies, as
    transfer_prepared_tensor returns a same-device tensor). sdxl_cohort_resource_plans + SdxlCohortMember
    (key: key_sdxl_unet, v_pred, zsnr, scheduler, the pass's steps, hires strength, members, padded chunks,
    inputs; base canvas symbols, hires the first latent's sides with the others' layouts keyed). The single
    planner's UNet alternatives are sdxl_unet_alternatives (SdxlUnetOptions: width, streamable, forced
    stream, depth), its UNet key key_sdxl_unet, both shared. The composite calls the cohort planner;
    metadata_batch_width/execution_batch (7 sites) and batch_width deleted. RNG unchanged: the same
    generators, seeds and draws in the same order (fb::randn calls at::randn with the generator).
    AUDIT 9 (12-17, Sonnet, 27f56425): no HIGH/MEDIUM; seed reproduction, RNG order, schedules, validation,
    scope order, the Meta path and the key's completeness verified. Fixed: the hires latent's rank checked
    before its dims are read; the cohort key returns no plan when a member's conditioning lacks the empty
    prompt (as the run requires); the geometry check's unguarded reads documented (the request's sizes stay
    out of every shape). Kept: the redundant prepared_input size check on the real path (cheap, cannot fail);
    messages reworded (no consumer matches them).
- [x] **P2** §9 deletions, including the duplication the audit found (recorded in Build progress as OWED):
  lora.cpp's and resource_liveness.hpp's best-fit pools become PoolSimulation; model_cache.cpp's residency
  list onto LruMap where its semantics allow; ResourcePlanCache (its promise/future build and check
  bookkeeping) deleted for plan_cache.
  READ 12-17: PoolSimulation (one best-fit simulation for the Meta allocator, ResourceLiveness and the
  evaluator) and the ResourcePlanCache deletion were DONE 12-16 (Build progress). The residency list: the
  host model pools kept an unordered_map plus a parallel std::list with an iterator in each entry (32
  sites). LruMap generalised instead of a sibling: an unbounded mode (the owner evicts by its own rule),
  peek (no recency bump), touch, contains, emplace (never replaces), erase_if, find_oldest_if; ModelPool's
  entries are one LruMap (Unbounded). Same orders: entries(), snapshot_values() and evict_to_fit_'s age rank
  most recent first; emergency_release's victim the oldest eligible; reap_dead's sweep. The stale-index
  branch (a list key with no map entry) cannot exist any more. WRITTEN 12-17, unbuilt.
  AUDIT 8 (12-17, Sonnet, db4ca959): no HIGH/MEDIUM; every site's order, retirement's re-fetch after the
  unlock, reap_dead's destruction order and the iterator validity verified. Fixed: erase_if's parameter no
  longer hides erase (should_erase); touch splices itself rather than relying on find; model_cache.hpp's
  unused <list> include dropped. Kept: the key stored twice (list node and index), as the old map and list
  did.
- [ ] **P3** Remaining work items 1-6 and 8-14 (section above "Contents"); item 7 is done. Each is crossed off
  there and here when measured.
  READING 12-17 23:11 local (owner check: logs/plan_snapshots/10.0.2.50.jsonl since build 5c461ff5, 20:36
  local = 02:36Z, and glucose's [plan] log lines). DISCARDS: 2 in the log since 20:36, both at 21:34-21:35
  (h3_text_encode, h3_dit_sample: "a ninth variant ... a size is pinned to a value"): E9 and E10, the frozen
  sizes, fixed and proven by round 39; 0 since, in every snapshot of every op. FAILURES 0. NOT SETTLED, and
  not judgeable yet: the record holds three windows (02:44-03:29Z, 03:49-04:29Z, 04:39-05:09Z: 46, 40 and 30
  min), each beginning on a new build, whose store starts empty (§8: per build hash), so each window is first
  sightings: "no variant yet" is the largest kind in every window (one per new key), then R3 coverage kinds
  (a symbol's range/values: verification traces as coverage fills), with "no variant applies" falling once
  E14-class splits are counted. Template answer share at each window's end (answered / (answered + full
  traces)): sdxl vae_decode 23% -> 32% -> 39%, vae_encode 15/30/25%, denoise_base 11/16/0%, moss ops to
  43-47% in the last window, ltx text/connect 43-50%, h3 dit 35-40%, h3 vae_decode 11-29%, tagger 99%;
  sdxl text_encode 0% by design (a key per prompt structure, E8 note). SDXL vae_decode's 290 keys in 30 min are
  structure, bounded: card 2 x hires 2 x tile rung 16 x batch 2 x local 2 x source.contiguous 2 (at most 512;
  every job plans one key per tile candidate), so its "no variant yet" count ends when the combinations have
  been seen; not a defect. Items 3, 4, 5, 8, 9, 11, 12 stay open: their closing reading needs hours of prod
  traffic on ONE build (traces per hour falling as coverage fills), and every test round on glucose starts a
  new build. Read again once a build has served prod for 6 h or more without a restart.
  WINDOW OPEN 12-17 23:14 local: glucose runs build 40bd5a0f (round 40's restart; every later commit, dfd0af2d
  and 520a5340, is comments, design text and a subsumed test only) and is not to be rebuilt or restarted for
  the reading: P3's closing reading is due from 12-18 05:15 local on logs/plan_snapshots/10.0.2.50.jsonl.
  READING 12-18 01:10 local (owner check; snapshots 05:19Z-07:09Z, 12, and 3,460 [plan] lines since 23:14 local,
  build 40bd5a0f). DISCARDS 0 (every op, every snapshot, and the log); FAILURES 0. Traces per hour, first hour
  -> next 50 min, and template answer share: sdxl vae_decode 1523 -> 597/h (44% -> 43%), vae_encode 254 -> 239
  (39 -> 48%), denoise_base 76 -> 31 (10 -> 0%), denoise_hires 26 -> 7, text_encode 66 -> 13; moss_vae_decode
  46 -> 24 (30 -> 41%), moss_init_latent 24 -> 25 (33 -> 48%), moss_text_encode 28 -> 25 (12 -> 42%),
  moss_dit_sample 26 -> 29 (28 -> 40%); ltx_vae_decode 48 -> 19, ltx_text_encode 10 -> 23 (50 -> 50%),
  ltx_connect 10 -> 6 (50 -> 79%); h3 ops 1-8/h; rrdb 20 -> 6. "No variant yet" fell in every op (sdxl
  vae_decode 340 -> 114, moss_vae_decode 26 -> 4). NOT SETTLED, and found why: E15 (R3 coverage that could never
  fill: unread family sizes and a size constant in practice). Items 3, 4, 5, 8, 9, 11, 12 stay open; this
  window is ended by E15's build, and the closing reading moves to a 6-hour window on E15's build.
  WINDOW OPEN 12-18 01:33 local (re-opened after audits 83-84; the 01:21 window on 0f849b9d ran 12 min): glucose
  runs 44b2bae4 (E15 with audits 83-84; plan_rules_check PASSED; audit 85's fixes, 12-18, are text and comments
  only), fresh store; not to be rebuilt or restarted until the closing reading, due from 12-18 07:35 local,
  unless a defect is found.
  WINDOW OPEN 12-18 03:55 local (09:55Z), the window for the closing reading: glucose runs 67c81815 (E15-E18
  fixed and proven; round 44 12/12 with 0 discards on a1c44853, the later commits a test seam unused by the
  daemon and the rules check, which PASSED with case (e)); fresh store (a new build hash). Not to be rebuilt or
  restarted until the closing reading, due 12-18 09:55 local, unless a defect is found.
  READING 12-18 05:10 local (owner check; snapshots 09:59Z-11:09Z, 70 min of the window on 67c81815, fresh
  store). DISCARDS 0, FAILURES 0; no [error] line since the restart. The first hour (09:59-10:59Z) is the store
  filling, as expected: "no variant yet" is the largest trace reason (sdxl vae_decode 39 of 66, vae_encode 71
  of 117), then R3 coverage (symbol values and ranges, loop count classes, division entries). Template share
  in that hour: sdxl vae_decode 28%, vae_encode 28%, ltx_connect and ltx_text_encode 69%, ltx_vae_decode 50%,
  h3 ops 30-43%; ltx's periodic checks pass. Training ops trace by the exact tier ("a new binding"), as
  designed. Items 3, 4, 5, 8, 9, 11, 12 stay open: traces have not settled after one hour of a fresh store;
  the closing reading is due 09:55 local (cron at 10:03).
  SETTLE TEST 12-18 05:20-05:50 local (owner: "if there are tests you can do to measure what you need to know,
  you should do them"; tools/testset/plan_paths/make_settle_set.py, fb_settle_{a,b,c}.jsonl): independent
  draws of 66 jobs each from prod's own distributions (prod_shapes_2026-12-16.tsv: Illustrious and NoobAI with
  hires to 2048x2048, MOSS, Anima, prod step counts 18-50, H3 at every length class 121/241/361/481, LTX), on
  glucose's window build without a restart; /plan read before A, between, after B. Pass A fills, pass B is
  held-out work from the same distribution.
  DISCARDS 0 and FAILURES 0 in both passes, every op (H3 at 361 frames, never traced before, included: item 4).
  Job errors 6, none the engine's: five hires assertions in the fixture (the engine puts hires output on its
  64 grid, pipeline.cpp hires_ratio_size, by design; the fixture asserted 2x exactly) and one LTX 208x312 (a
  prod shape from before the owner's 256x256 floor of 12-16, config.hpp nvenc_min_*, which makefoxsrv also
  refuses). The fixture now follows both rules.
  A -> B: sdxl denoise_base full traces 104 -> 65, share 29 -> 43% ("no variant applies" 36 -> 8, "no variant
  yet" 24 -> 6: the variants are made; what remains is R3 coverage: symbol values 27, division entries 12,
  ranges 12); denoise_hires 34 -> 16, 12 -> 30%; MOSS DiT 0 -> 50% (only R3 ranges left); LTX VAE decode 0 ->
  50% ("no variant applies" 8 -> 0); vae_decode 1,683 -> 1,213, 47 -> 53%. Template evaluation p99 at most
  33 ms (h3_vae_decode), SDXL ops at most 6.5 ms, vae_decode 0.4 ms.
  vae_decode's count is R3 working as designed, not a defect: the scheduler plans several (tile, batch)
  alternatives a job, each its own key, and a key answers unverified only after 8 values of its latent-side
  symbol (source.2) and the range of its unread width and height (E15's rule) are verified; each such
  verifying trace costs about 10 ms (log: ms=9.9-14.3), so a job pays about 0.25 s of planning while its keys
  fill, and coverage persists in the store (item 10's first-day cost). Pass C, a third draw, measures the trend.
  PASS C (05:52-06:15 local, 66 jobs, the corrected fixture): 66/66 passed, DISCARDS 0, FAILURES 0. Over the
  three passes (198 prod-shaped jobs, every family glucose serves): no discard in any op, so correctness on prod
  shapes is proven (R4 found no template answer under its trace). Settling, A -> B -> C full traces: sdxl
  vae_decode 1,683 -> 1,213 -> 917 (share 47 -> 53 -> 60%), vae_encode 171 -> 183 -> 165, ltx_dit_sample 4 -> 2
  -> 0 (100%), ltx_vae_decode "no variant applies" 8 -> 0 -> 0 (only coverage left), MOSS 10 -> 8 -> 12 traces
  on a key count that grew 8 -> 12. sdxl denoise_base 104 -> 65 -> 65 is NOT yet settled, and the cause is
  measured, not guessed: its key count keeps growing (25 -> 49 -> 55 -> 67 keys, 31 -> 123 variants: model x
  sampler x card x alternative), and the commonest reason is the step count, a read symbol (sigma tensors and
  the step loop's count), which R3 asks verified at min(8, legal) values per key: "symbol steps verified at N
  of 8" 53 and "steps outside its verified range" 24 of the last 140 denoise plans, then division entries 22.
  Prod's steps concentrate on 20/30/50 (item 10), so a key reaches 8 step values only over many jobs. Nearly
  every template answer is still verified (outcome template+verify 100 of 140; unverified template 4,
  periodic check 4), so a verifying trace (about 1.3 s for denoise, 10 ms for vae_decode) is the per-job cost
  while keys fill. That cost is bounded per key and persisted in the store, but the store is keyed by the build
  hash, so each rollout begins the fill again (item 10's first-day counts are per build).
  Items 3, 4, 5, 8, 9, 11, 12: correctness closed (0 discards on prod shapes at every size, length, token count
  and step count drawn); settling shown for every op but sdxl denoise_base and hires, whose keys are still
  filling. They close when glucose's prod record (closing reading, 09:55 local) shows denoise traces falling
  per job as the keys fill.
  READING 12-18 03:10 local (owner check; snapshots 07:39Z-09:09Z, build 44b2bae4). DISCARDS 6: E16 (sdxl
  denoise regional prompts, aten::dropout), found, fixed, the window ended by its build. FAILURES 6 (the same).
  E15 effective: ltx_text_encode 19 -> 0 traces/h, share 57 -> 100% (positive.embedding.1 gone from every
  reason); ltx_connect 19 -> 2/h (75%); ltx_vae_decode's second-window traces all periodic checks; no "verified
  at 1 of 8" repeats on one key; unread symbols at "1 of 2" while their second values arrive. sdxl vae_decode
  674 -> 2256/h in the second window is traffic (995 answered against 471; share 41 -> 47%), its 474 keys still
  filling (structure, bounded at 512: the 12-17 reading). Items 3, 4, 5, 8, 9, 11, 12 stay open.
- [x] **P4** INVENTORY (12-17, owner: "write it ALL, every plan, every model, every family, before a single bit
  of code runs again"). Read item by item against the code; what is still UNWRITTEN:
  - [x] **P4a** §12 "Rules, differential": a unit tool running every plan rule (plan_rules.cpp) against
    LibTorch's own Meta kernels over random shapes, comparing sizes and strides. WRITTEN: see P4c.
  - [x] **P4b** §12 "Expressions": ExprPool's evaluator and its proofs (prove, range, modular) against brute
    force over small symbol ranges. WRITTEN: see P4c.
  - [x] **P4c** §12 "Safety" and item 13's R3 half: a rule deliberately broken is caught by R1; an operator
    with no rule sends its key to the exact tier; a size read as a plain number (raw_size) is a guard that
    refuses a different value; a deliberately unchecked path (a loop count read as a plain number) is caught
    by R3/R4. WRITTEN (P4a-c): tools/plan_rules_check.cpp (de6f0f92), target plan_rules_check (host-only,
    Meta tensors, seconds). ~190 cases over every ruled operator family (unary, in-place, binary with
    broadcasting, integer/bitwise, the Dim wrappers, matrix products, norms, convolutions, pooling,
    resampling, factories, indexing), each traced with symbolic sizes and compared at 24 random other
    bindings with LibTorch's stock Meta kernels (sizes, strides where the size exceeds 1, offset); a binding
    a recorded guard refuses is skipped, as the template would. Expressions: random trees over three
    symbols (one with a modulus) against a plain interpreter at every binding, with range(), modular() and
    prove() checked against the same brute force. Safety: a deliberately wrong layout caught by R1; an
    unruled operator (aten::cumsum) fails the trace; a size read through raw_size or Dim::value() pins
    the template (a compiled variant refuses n = 7 with the failed guard named). Runs at the milestone.
  - [x] **P4d** Anima steps as a symbol (item 9, "to examine"): EXAMINED, stays a key field. Anima's
    guidance-interval CFG (anima_pipeline.cpp, kCfgLo 0.15 / kCfgHi 0.75 of the step INDEX, on by default
    and in every burrow's INI: conf [anima] cfg_interval = true) runs the uncond forward only on the middle
    fraction of the steps, so which passes carry the second forward moves with the count: the same reason
    MOSS keeps steps keyed. A symbol would be sound only with cfg_interval off, which no burrow runs.
  - [x] **P4e** DUPLICATION (rule: every duplication converted; owner 12-17: "do the work, the best version, no
    matter the cost"). The search for private BlockPrefetcher walks found FOUR siblings of
    StreamedBlockSequence::run, all converted onto the shared session (run_blocks), so every streamed walk is
    one plan repeat and one implementation:
    - H3 DiT (08d7651d): one walk resident or streamed; First-Block-Cache as two walks, [0,1) then [1,N),
      each pairing every prefetch with its wait (a skip strands nothing); session stage-scoped
      (begin/end_stream_session in stage DiT sampling, Anima's and MOSS's rule); load_block/free_block are its
      loader and release.
    - LTX DiT (1364c833): forward and forward_av both one walk (forward_av's resident loop was not even a plan
      repeat before); First-Block-Cache likewise two walks; session stage-scoped in stage_dit_sample;
      prime_prefetch_/issue_prefetch_/ltx_prefetch_depth removed.
    - Qwen3 encoder (7b856567): run_layers_ is run_blocks over the session (lazy, kept with the model as its
      rings were).
    - S3 DiT (a312707b): the three groups (context refiner, noise refiner, layers) are ranges of one session;
      StreamedBlockSequence gained the KeyMapper (the host names differ from the module's); the LoRA merge and
      the non-perturbing NaN probe run after each block's wait, as before.
    Shared: keyed_block_source (a host source whose block is every host tensor under a prefix, for loaders that
    read the file's own packed representation: H3, LTX, Qwen3). Removed as unused: BlockPrefetcher's
    largest_block_bytes_ (the depth and ring entries are the committed plan's). NOT a duplication:
    ltx_text.cpp's projection stream (row slices of one weight, no module and no host block source).
  - [x] **P4f** A1-A5, C1, D1-D4, D7, D8, E1: every fix WRITTEN (commits in each item); each is crossed off
    when the milestone run shows it.
  - [x] **P4g** P3 items as code: 2 done; 3 (the evaluation tool) is tools/plan_eval_bench.cpp; 5 (token
    counts as symbols) already in code; 9 SDXL done, Anima and MOSS keyed by decision (P4d); 12 written; 13
    written (compile half in plan_access.cpp, R3 half P4c); 14 answered. Items 1, 4, 6, 8, 10 and 11 are
    MEASUREMENTS of written code, run at the milestone (owner ruling 4: none before the whole plan is code).
  - [x] **P4h** Round-18 bench findings (plan_eval_bench, before ruling 4), recorded: (1) the daemon's
    2.2-4.7 ms SDXL evaluations against the bench's 0.6-1.05 ms are the IDLE CLOCK: the schedutil governor
    drops a core idle for 200 ms to ~1.2 GHz, and the first evaluation after idle runs ~2.5x slower
    (--idle 200 --flush: 1.3-2.1 ms); NUMA placement measured negligible. (2) PoolSimulation reserved
    size+1 exactly, reallocating every new slot (quadratic): geometric reserve_at_least halved the replay
    (SDXL denoise 0.95-1.05 -> 0.6-0.85 ms; hires ~0.5; LTX text 0.58). (3) The plans phase walks the uses
    once (per-draft sums, attach deduplicated per draft and use group) and atom-free value nodes are split
    from atom-reading ones (atom_nodes_). Audit 40 (bench, plan_store read_file): exists() could throw
    (error_code form now), the CMake comment order and the bench's includes and notes; all fixed.
  - [x] **P4i** plan_rules_check FIRST RUN (12-17, build fdae5d75): 183 cases, 4079 comparisons, expressions
    480 trees exhaustive and every prove() verdict right, safety 6 checks: ALL PASS except two groups:
    (1) aten::logical_not/logical_and/logical_or/where/__lshift__/__rshift__ reach their rules with NO outputs
    (RecordFunction gives the observer none for these: "missing output 0"), so a trace through one fails and
    its key is served exact (never wrong, slower). INVESTIGATED (plan_rules_check --operators, 12-17): LibTorch
    2.13 records NO outputs for these operators, functional and out= alike, and the out= argument it records
    keeps its pre-resize shape ([0]) at the operator's end: the outputs are unrecoverable from the observer
    (a recovery from out arguments was written, d5eca0c2, measured to hand the rules stale shapes, and reverted,
    dbc4545f). They stay refused (exact tier). None is on a released family's path: round 19 served every key
    by template (exact_keys 0, failures 0). FIXED (75250b13): the root is stock LibTorch's Meta forms of these
    operators, which leave the out argument at [0] (the abs.out case, already overridden): Meta kernels
    registered for logical_not.out, logical_and.out, logical_or.out, where.self and __lshift__/__rshift__
    (.Tensor, .Scalar) through TensorIterator, as their CPU kernels; the observer then sees real outputs and
    the rules pass. aten::stack FIXED: it was a TRANSPARENT composite, but its Meta decomposition (cat, then a
    view to sizes it computes as plain numbers) pinned those sizes guarded only by the element count, so a
    binding of equal count was answered with the traced shape ([4,2,9] for [6,2,6], 72 each): a real wrong
    answer the differential test caught. stack is now ruled itself. plan_rules_check: PASSED, 0 failures, on
    seeds 1, 2, 3 and the default (182 cases, ~4300 comparisons). Audit 43 (kernels, stack, forcing): CPU
    scalar operands allowed and the output device taken from the first non-scalar operand (LibTorch's
    out_device); forced LTX streaming clears the stream_when_best gate (else a gated forced stage could be
    left with no plan) and offers no graph; the always_stream doc corrected. All fixed 2088a0ef. (2) aten::stack on two equal inputs: every other
    binding refused by a guard (the rule pins a size). Both open; neither is on a released family's measured
    path (rounds 1-18 traced every family's ops with 0 discards). Audit 42 (streaming conversions): HIGH
    keyed_block_source stripped the host prefix first, breaking diffusion-Qwen3 hosts that keep file keys:
    FIXED fdae5d75 (given form first). LOW items: H3/LTX manifests count every tensor under a block prefix
    (harmless for resident sources); S3 group order implicit; Qwen3/S3 sessions model-lifetime as before.
  - **ALL PLAN CODE WRITTEN** (12-17; P4e done, see above).
  - **ROUND 19 (12-17, build fdae5d75, glucose): MILESTONE PASSED.** target_plan_p1 25/25 (SDXL, MOSS, Anima,
    LTX, H3), target_h3_vae 2/2, target_sdxl_vae 12/12; 0 [error] lines. Plan cache: 5650 evaluations, 528
    keys, 726 variants, memo hits 5553, exact keys 0, failures 0. Template evaluation (daemon, eval_ms) p50
    0.15 ms, p99 1.25 ms, max 2.07 ms, against the old system's 14-40 ms per job (ruling 2: not worse; it
    is ~10-100x better). plan_rules_check: all pass but the P4i operators.
  - **ROUND 20 (forced streaming: always_stream = h3_dit, anima_dit):** p1 25/25, h3_vae 2/2, 0 errors;
    Anima's DiT streamed (5 sessions); H3 kept its DiT resident by the short-video rule (<= 5 s and fits:
    resident even when forced).
  - **ROUND 21 (H3 10 s, 241 frames, forced to stream; plus LTX):** 3/3, 0 errors; both H3 DiT stages ran
    streamed=true through the converted StreamedBlockSequence walk (stage-scoped sessions begun and ended);
    frames coherent (2-step test jobs, no black or NaN). LTX's streamed alternative is offered only when
    clearly best (glucose: stream_when_best), so LTX's converted streamed walk, Qwen3's and S3's run on the
    cards that stream them; their resident walks ran in rounds 19-21.
  - **always_stream extended (8bf9be95):** ltx_dit and diffusion_qwen3 honoured (only the streamed
    alternatives, keyed), as h3_dit and anima_dit were; H3's text encoder by [minimax_h3] stream_text_encoder.
  - [x] **P4j** Z-Image and Flux2 DiT/VAE stages onto traced plans (FOUND 12-17, round 23-25). CLOSED 12-17:
    every IMPLEMENTED item below written and audited (audits 45-49), built in builds 26-28; the runtime round
    skipped by OWNER ORDER 12-17 ("we dont use zimg or flux right now, skip them"; no burrow serves either).
    Their first runtime use is to run round 26's set (tools/testset/round26_zimage_flux2.ini) first. Rounds 23-24: the
    Z-Image text encode was refused at its first attention: its plan traced at the configured Half while its
    pipeline ran bfloat16 (the error named neither; it now names the geometry run and the declared ones,
    the first eight, with cards). FIXED: ONE answer, family_fixed_dtype/family_compute_dtype (model.hpp), for the
    dispatcher's pipelines, every image/video plan, host preparation (which converted the Z-Image/Flux2 text
    encoder at a third, independent answer), the Flux2 noise and LTX image plans, Anima's shape/payload and its
    training text shapes (audit 44, e17b4e6b..055a9fae). Round 25: the Z-Image text encode then RAN; the DiT
    starved ("no complete plan yet"): zimage_dit_sample, zimage_vae_decode, flux2_dit_sample, flux2_vae_decode
    are still the "image-family-operator-migration" placeholder (no drafts, no attention plans), and their
    pipelines still reserve by the old seeded coefficients (kZImageDitSeedBpp, kFluxVaeDecodeSeedBpp), poll
    free VRAM to pick a VAE tile, and always stream the S3 DiT whatever the card. No burrow serves either
    family (every card denies them), but both are known broken under the new system, which the owner's rules
    forbid leaving: DESIGN (Anima's component_drafts is the pattern): the stage body runs on Meta under
    MetaOperatorPlanningScope over shape modules bound to the prepared weights; resident and streamed (depth
    1..max) alternatives from the block layouts; the VAE tile set and batch from the plan (vae_tile_ladder),
    never a free-VRAM poll; LoRAs as the plan's traced work; the seeded reservations and ensure_vram_for_stage
    removed (the committed plan is the reservation, as for every migrated family).
    IMPLEMENTED (12-17):
    - [x] Z-Image (8686075f): ZImagePipeline::resource_plans replays stage_dit_sample / stage_vae_decode on Meta
      over shape modules checked against the file headers; resident (no LoRA, no always_stream = zimage_dit)
      and streamed depth alternatives; forward_count from the replay's own forwards; the VAE over the tile
      ladder (vae_tile_ladder, kZImageMinVaeTile = 8) and batch ladder; plan_components keyed as the
      loaders' caches (":dit" / ":dit:streamed", bf16, "s3_dit"; ":vae", fp32, "vae"). load_dit follows the
      committed plan (a held DiT of the other representation is let go). expected_* bytes, the prefetch
      setter, ensure_vram_for_stage and the Component enum removed. Self-caught before build: placeholders
      for forward_count and depth (now the replay's count and the block count), a CUDAGuard on Meta
      (OptionalCUDAGuard).
    - [x] Flux2 (66368cdc, eeb23dc6): the DiT on the shared streamed walk (one forward over run_blocks, the
      walk's default release; its synchronous load/sync/unload loop and forward_streamed removed); the same
      planner shape as Z-Image (resident unless always_stream = flux2_dit; streamed 1..max); load_dit by plan;
      the VAE decode tiled by the plan's tile and batch over the decoder's own latent (MOSS's decode); a
      missing DiT or VAE tensor now throws (it was logged and the parameter left uninitialised).
    - [x] Duplication found and converted on the way: the FLUX.2 VAE's patch/unpatch, decoder latent,
      patched latent, tile overlap and minimum tile (MOSS and Flux2 had two copies, flux2_vae.hpp now);
      streaming_ring_bytes and stream_blocks (54b62433), one ring arithmetic for every streamed residency:
      Anima, MOSS, H3, SDXL VAE and Z-Image counted each ring entry UNALIGNED while Arena::ensure_ring carves
      align_up(entry) (512 B), an under-count of up to 511 B per slot per layout; LTX and the Qwen3 text plan
      were right; now all are.
    - [x] FOUND: the per-card [GPU-...] prefetch_depth was ignored by every planner (each read [defaults];
      only the old Flux2/Z-Image setters read the card's), and the image families ignored
      prefetch_depth_override. ONE answer now, card_streaming_depths(card, family_ceiling): the override
      forces its depth (the only one offered); else the card's own value; else a family's measured ceiling
      (H3 DiT 16, H3 text [minimax_h3] text_prefetch_depth, LTX 4: unchanged behaviour on a default card);
      else [defaults] prefetch_depth. Every planner (SDXL VAE/CLIP/UNet, H3, LTX, Anima DiT/VAE, MOSS,
      Z-Image, Flux2, diffusion Qwen3) uses it and keys its maximum and forced flag. card_gpu_config is the
      one card-to-[GPU-...] lookup (four sites had their own, one silently falling back to [defaults] for a
      card without a lane: it now throws).
    - [x] Dead code removed: reserve_for_stage and StageComponent (no callers left), Flux2's
      ensure_vram_for_stage/Component/set_dit_prefetch_depth, the Z-Image/Flux2/ESRGAN seed coefficients,
      configure_lookahead's ignored parameters and its auto-tuner documentation (the depth is the plan's).
      FOUND: ten [defaults] knobs (vram_admission_reject, vram_emptycache_min_reclaim_mib,
      vram_prefetch_reserve_mib, the four defrag/frag keys, ...) were parsed into fields nothing read while
      main.cpp claimed the parser rejected them: now one warn-by-name table (with the two retired video keys),
      fields and example-INI entries removed.
    - [x] The "image-family-operator-migration" placeholder removed: every family that reaches
      image_family_resource_plans (Z-Image, Flux2, Anima, MOSS) has its planner; any other now throws.
    - [x] Audit 45 (8686075f..eeb23dc6) and build 26's compile errors, all fixed 8aa094b0, 87e1817d. HIGH:
      8686075f's removal of the byte-summing helpers also cut Z-Image Impl's constructor, destructor,
      empty_cache and unload_* (restored); Flux2DiTImpl was Cloneable with a unique_ptr session (now a plain
      Module, as S3, constructor out of line; nothing clones modules); the streamed DiT payloads lacked the
      prefetch depth while the cached module's session keeps its rings at its first depth, so a deeper later
      plan would fail Arena::ensure_ring (depth now in the payload and plan_components, as Anima's);
      config_check read the retired defrag field. MEDIUM: Z-Image's decode had dropped the request's
      tile_overlap (restored: request, else max(8, tile/8)); a card's prefetch_depth = 0 (old "auto") now names
      no ceiling. The DiT host master was captured for resident loads too: now streamed loads only. CORRECTED
      (12-17, after audit 46): this was NOT an 18 GB duplicate as first written: capture_file_to_host takes
      materialize_ready views of the source's prepared storage (conversions are made once, on the CPU
      preparation stage, and memoised), so any number of masters over one file share its physical pages;
      the change saves a master object and its build billing only. Kept by decision: stream_blocks throws where MOSS used to
      clamp (blocks above the resident count are a planner error, never silently clamped). LOW/NIT fixed: dead
      Flux2VAEImpl::decode and the streaming source's fallback path, replayed LoRA logs, stale comments, the
      tool's duplicated overlap formula. (eeb23dc6's message says ten retired knobs: the table has nine.)
    - OWNER 12-17: "we dont use zimg or flux right now, skip them": their code must compile; no Z-Image/Flux2
      runtime round. Audit 46 (no HIGH): its MEDIUM (one host master per depth payload) is NOT a cost: masters
      are views of the source's one prepared storage (above), as the diffusion-Qwen3 masters per depth already
      were. LOW/NIT FIXED: the dead file-fallback field and its setter removed from all three streaming
      sources (Qwen3StreamingSource, DiTStreamingSource, Flux2DiTStreamingSource: enabled by the host master
      only), the stale comment, the now-unused <filesystem> includes. plan_rules_check (build 26): one FAIL,
      meshgrid: arange(6, dtype=float) refused as ambiguous because the dtype argument (kFloat = 6) is
      integer-encoded; the new isnan case shifted the seed's draws onto 6. FIXED 361e2fbc: enum-typed arguments
      (ScalarType, Layout, MemoryFormat, from the operator schema) never make a size ambiguous; in production
      it was a needless exact-tier fallback whenever a size equalled an enum value.
    - [x] Build 26 + round 26: the daemon built; plan_rules_check one FAIL (meshgrid, above); the broad p1 run
      stopped by owner order 12-17 ("don't waste too much time with synthetic workload tests, focus on proving
      only the paths you aren't confident with yet"; "real prod traffic will test it"): in its first 2 minutes
      0 [error] lines, template evaluation p50 0.17 ms, p99 2.3 ms.
    - [x] Build 27 (c63a9dc4: audit 46/47/48 fixes, the file-fallback field removed everywhere, the H3 text
      encoder's dead path parameter, the operator schema read lazily) + ROUND 27 (targeted, tools/testset/
      round27_targeted.ini): always_stream = h3_dit, anima_dit, ltx_dit, diffusion_qwen3 and the H3 text
      encoder streamed, plus one MOSS job (the shared FLUX.2 VAE helpers): PASSED 5/5, 0 [error] lines;
      streamed=true ran for h3_dit_sample x2, h3_text_encode, anima_dit_sample, anima_text_encode,
      ltx_dit_sample (the aligned ring sizes and card_streaming_depths in use). plan_rules_check: the meshgrid
      FAIL remained: c10::Argument::type() is the boxed form (int for an enum); the enum is real_type().
      FIXED 65ffd655.
    - [x] Build 28 (65ffd655; audit 49 of it: no findings): plan_rules_check PASSED 0 failures (183 cases,
      480 guards proved); glucose restarted onto it 12-17 15:2x, answering in 15 s, 0 [error] lines at boot.
      Ready for prod traffic (owner: glucose returns to prod within the hour, ready or not). (Z-Image resident and always_stream = zimage_dit with glucose's
      deny lifted for the run; Flux2 if a checkpoint is present; target_plan_p1 regression).
    - Recorded, not done: Z-Image's DiT/VAE plans are the exact tier (sizes and inputs keyed); a template over
      the token count is a later speed item, not a correctness one (evaluation stays inside ruling 2's bar).
  - **ROUND 22 (every converted walk forced to stream):** plan_rules_check PASSED; H3 DiT (2 stages), H3 text
    (Qwen3 encoder walk, 1), LTX DiT (1), Anima DiT and its diffusion-Qwen3 text (1 each) all streamed=true and
    passed, 0 [error] lines. The Z-Image job was refused by glucose's configuration (every lane's
    deny_capabilities lists zimage), not by code: round 23 lifts it on the 5090 for one run. Then: one build, one glucose restart, the milestone tests
    (target_plan_p1, target_h3_vae, target_sdxl_vae, plan_rules_check, the P3 measurements), the bar being
    "not generally worse than the old plan system" (ruling 2).

### Known issues (each fixed before the next build)
#### A. Templates the compiler rejects

- [x] **A1** H3 VAE decode: "R2: allocation 711 (7340032 bytes) made by aten::bmm inside aten::linear is no output's
  storage". Reproduced by tools/testset/target_h3_vae.ini (2 jobs, 33 s). Site: minimax_h3_vae.cpp:489,
  `x_embedder->forward(z.flatten(2).transpose(1, 2))`, a linear on a transposed (non-contiguous) [B, N, C]
  input. LibTorch's linear sends it to matmul, which does not fold it into one mm but runs bmm on the
  strided operand. The plan rules (plan_rules.cpp: linear, matmul, bmm) do not model that path's result.
  FORWARD FIX: the rules follow LibTorch's own matmul decomposition (not a .contiguous() at the call
  site, which would change the kernel and the output bits). Status: RESEARCH.
  ROOT CAUSE FOUND: LibTorch counts every Meta tensor as tensor-subclass-like (ATen/TensorSubclassLikeUtils.h:49,
  kTensorSubclassLike includes BackendComponent::MetaBit). linear (Linear.cpp, quoted from PyTorch main/v2.10,
  same body) on a non-contiguous 3-D input with bias skips _flatten_nd_linear, runs at::matmul (should_fold
  fails on the transposed strides, so expand/reshape views + bmm + _unsafe_view), then adds the bias with
  `output.add_(bias)` on CUDA but `output = at::add(output, bias)` when isTensorSubclassLike(bias): on Meta an
  extra output-sized allocation, and the bmm result freed inside linear. R2 is right: the Meta trace does not
  do what CUDA does. Also: should_fold returns true early when the weight requires grad (a reshape copy + mm),
  so a parameter's requires_grad flag changes the decomposition: the trace must see the same flag as service.
  VERIFIED (12-17): every target_h3_vae run since round 19 (2/2) and round 27 (h3_vae_decode streamed and resident) shows no discard: GET /plan h3_vae_decode discards {}; no "served by exact traces" line.
- [x] **A2** (discovered with A1) The class: every LibTorch composite whose branch reads isTensorSubclassLike
  (or other Meta-only conditions) can make the Meta trace diverge from CUDA, in the exact tier too (its peak
  then counts Meta's extra allocations). Enumerate every such composite the engine calls (the 135 ruled
  operators and their decompositions) and make the trace reproduce CUDA's allocations for each.
  RESEARCH DONE (12-16 21:00): every isTensorSubclassLike/areAnyTensorSubclassLike use in ATen native at
  LibTorch's exact commit cf30153c (fetched; GitHub code search lists 13 native files): inference-relevant
  are linear's bias add (Linear.cpp:135, an extra allocation on Meta) and matmul 3-D @ 3-D with batches that
  differ and one equal to 1 (LinearAlgebra.cpp:2120/2124: Meta squeezes and folds, reshape may COPY, then mm;
  CUDA expands and runs one bmm). reshape (TensorShape.cpp:2048) is view vs _reshape_alias: no allocation
  difference. max_pool1d's branch is taken on CUDA too (not CPU). The rest are backward or loss functions
  (EmbeddingBag, index_select/gather/masked_select backward, trace_backward, losses, quantile, isclose,
  matrix_rank, linalg error checks): not on inference paths. Other Meta-vs-CUDA divergence: Meta kernels
  can return different strides from CUDA kernels (PyTorch's fake-tensor docs; reflopai issue 123: meta
  convolution keeps contiguous where the device kernel follows channels_last), and composites branch on
  is_cuda(). Prior art: PyTorch's CrossRefFakeMode (torch/_subclasses/fake_utils.py) runs every op both
  real and fake and compares sizes, strides, storage offset and aliasing; published FakeTensor memory
  estimators (arXiv 2602.17817; dev-discuss "measure memory without running it") report underestimates
  and do not address composite divergence. No published fix: ours follows.
  DESIGN: (1) fb::linear and fb::matmul (plan_access, the fb:: convention: on a real tensor exactly
  at::linear / at::matmul, so service kernels and bits are unchanged; on a Meta tensor, LibTorch's CUDA
  branch spelled out with the same operators: linear = 2-D addmm | contiguous flatten + addmm +
  _unsafe_view | matmul then add_ in place; matmul's batch-1 broadcast = expand + reshape + bmm +
  _unsafe_view). Every at::linear / torch::linear / F::linear / at::matmul call in an inference forward
  is converted (kernel_tuning::linear's fallbacks included). Each mirrored branch cites Linear.cpp /
  LinearAlgebra.cpp at cf30153c; the LibTorch version is pinned by the build. (2) A cross-reference check
  in the style of CrossRefFakeMode: plan_crossref (a daemon diagnostic, off in service) runs one job on
  CUDA with the RecordFunction observer and, per outermost operator, compares output sizes, strides,
  offset and the in-operator allocations (count and bytes from the CUDA caching allocator's trace) with
  the Meta trace of the same job. Every mismatch it reports is a new item in this list. Run once per
  family over the targeted sets; its results are recorded here. Status: (1) WRITTEN 38bda75c (every linear/matmul call converted;
  rules refuse the diverging branches); verified by target_h3_vae.ini after the build. (2) REVISED: an op-by-op
  CUDA/Meta stream comparison cannot align: the two runs legitimately differ in operators (Meta stand-ins
  for fp8/int8 weights, hand kernels that only run on CUDA, managed attention), so CrossRefFakeMode's
  per-op pairing does not carry over. The check that does carry over is per stage, from the existing
  execution-claim accounting: [execution-fit] (6da9bda4) logs each stage's planned bytes against the peak it
  used; overdrafts were already warned. A stage that misfits is then bisected by operator. WRITTEN; read
  after every targeted test from the next build on, and each misfit becomes an item here.
  VERIFIED (12-17): (1) by A1; (2) [execution-fit] read after every round: rounds 19-27 0 overdrafts (round 26 138 lines, round 27 25).

- [x] **A3** (build 662fb658, 12-17 targeted tests) SDXL text_encode: "no template: operator aten::argmax has no
  shape rule" (clip_g.cpp:164, the EOS position: input_ids.argmax(-1)); a regression of P1b's move of the
  CLIP planner onto templates. WRITTEN: plan_rules' argreduce for aten::argmax/argmin (no dim: 0-d; a dim:
  removed, or 1 with keepdim; no dim with keepdim keeps the rank as ones, as ATen's meta function
  resize_reduction does over every dim). Verify with the next targeted run.
  VERIFIED (12-17): rounds 5-26 template SDXL text_encode (round 26: 14 text encodes, 0 "served by exact traces" lines).
- [x] **A4** (CLOSED 12-17 by the owner's ruling: "when did we set 2ms as the bar??? Work on completing the
  larger items and the entire plan before nitpicking speed." The 2 ms bar was this design's own number, never an
  owner requirement. Measured to the end below (round 36: the remaining live cost is the idle core's clock, the
  uclamp option recorded); speed work resumes only after the plan is complete and only if the owner asks. The
  defects the measurements found were fixed: the periodic settle (DPM++ 2M replayed every step), UniPC's head,
  the escape tail.) (same run) Evaluation time, first reading from GET /api/v1/plan (Remaining work 2): SDXL
  denoise_base 13 answers p50 117 ms / p99 119 ms; denoise_hires p50 2.1 / p99 60 ms; vae_decode 314
  answers p50 0.56 / p99 75 ms; tagger 5,040 p50 0.12 / p99 0.15 ms. Every targeted job is a new size, so
  most evaluations prepare their operators for a new geometry (counted by design); the denoise's 117 ms
  every time is to be split into preparation and evaluation before judging the 2 ms bar. Also: the tagger
  seat sweep brought 2,164 full traces for R3 coverage (762 range, 1,402 values) against 5,040 answers.
  DIAGNOSED: (1) every 117 ms denoise answer was a template+verify at a size new to the card (the log's
  outcome lines), whose evaluation prepares the library operators for that geometry (prepare_use misses:
  cuBLASLt heuristics, convolution algorithms, attention plans), work execution needs anyway and cached per
  geometry; it was inside the measured time. FIX WRITTEN: prepare_use times its misses per thread
  (operator_preparation_ms); plan_stage subtracts them from the answered and unanswered times and reports
  them as their own `preparation` quantiles, so the 2 ms bar judges the evaluation. (2) the tagger sweep
  went rows then columns, so every new side lay past the range verified so far and traced (5,044 grids in
  2,061 ms at startup). FIX WRITTEN: the sweep visits each side's extremes and eight values across its range
  first (the other side 1), then the rest; the same grids and seat (each field's largest over all), with
  the verification covered after about 16 traces. Verify both with the next run.
  ROUND 26 (12-17, build 26, every key cold, per op from the log's eval_ms): SDXL vae_decode n=183 p50 0.16
  p99 0.47; vae_encode n=28 p99 0.30; denoise_hires n=4 p99 0.90; text_encode n=2 0.77; denoise_base n=6
  p50 1.75 max 2.68; MOSS DiT n=4 p99 1.14, text 0.90, init latent 0.02; Anima DiT n=1 0.20, Anima text n=1
  2.28 (one cold first evaluation; its layer stack is already a plan repeat through run_blocks, so the
  "layers as repeats" NEXT above is done). Over the bar only at n <= 6 on cold first evaluations (the
  idle-clock effect P4h measured, ~2.5x). The bar is judged at p99 over prod traffic: glucose's GET /plan
  per-op histograms once it serves prod (owner, 12-17: "real prod traffic will test it").
  AUDIT 16 (12-17, Sonnet; e540b37a, c0a4244b): no HIGH/MEDIUM. Fixed: argmax with no dim and keepdim
  (6eb5bc2b, before the report); the largest grid's tie broken by its rows-then-columns rank, so the seat's
  first-forward picture is the old one whatever the visit order. Kept: preparation of variants that did not
  apply is reported with the answering call's (one sample a plan_stage call).
  ROUND 34 (12-17, build 38): SDXL denoise_base answered p99 8.24 ms (n=6), every other op under the bar. The
  over-bar key: 1216x832, DPM++ 2M Karras, 30 steps (eval_ms 5.7 on the 5080, 8.2 on the 5090); the other
  denoise_base keys 0.9-1.6 ms. Offline (tools/plan_eval_bench on the 10 stored denoise_base templates, warm):
  DPM++ 2M 2.9 ms, 86,341 replay operations against Euler A's 22,267 at 50 steps. DIAGNOSED with plan_eval_bench
  --loops (new: each loop's count at the evaluated binding, head, middle, tail, reach) and a settle trace: the
  step loop compiled with a middle (head 2, tail 1) but the replay never skipped it: from the first middle pass
  the graph pool's best fit alternated between two slots of different sizes, live bytes 5.3 / 10.2 MB in turn
  (charged bytes are the slot's), so no two consecutive passes had the same shape and all 30 steps replayed
  (1,080 inner passes skipped = 30 steps x 36: every step's inner loops, the step loop itself never).
  FIXED (66db5a80, DECISION PERIODIC SETTLE): the settle test looks for the shortest period P <= 4
  (kSettlePeriods) the last passes repeat with: each of the last period's passes the same shape as the pass a
  period before it, with the same, non-negative rise over each of the last two periods; whole periods are
  skipped (the rest, under one period, run), instances moved by r (a multiple of P keeps every phase), kept
  instances copied from the last period's pass of the same phase, nonzero by a period's sum, the sims by a
  period's rise, new slots a period's in pass order, the peak the highest phase's risen. The window is
  max(3P, reach + 3P - 1) (P = 1: the old max(3, reach + 2), so period-1 loops are unchanged). This is the
  software-pipelining steady state with a kernel of more than one iteration: a value whose lifetime exceeds one
  iteration ping-pongs between buffers, and the steady state repeats every k iterations (Lam, "Software
  pipelining: an effective scheduling technique for VLIW machines", PLDI 1988, modulo variable expansion; Rau,
  "Iterative modulo scheduling", MICRO-27 1994, https://dx.doi.org/10.1145/192724.192731: prologue, a kernel
  repeated in steady state, epilogue); circuit simulators skip a detected periodic steady state by whole
  periods only (US 7219047, "Simulation with convergence-detection skip-ahead"), as here. Result: DPM++ 2M
  33,301 operations, 1.3 ms warm, 1.5 ms with caches flushed; Heun (hires) 1.9 -> 1.3 ms; every SDXL
  denoise_base template under 1.6 ms cold.
  ALSO FOUND by the new step-loop check (7f7f77fc): UniPC's step loop had never compiled with a middle: its head
  is its warm-up (order 3: 2 steps) plus its history's reach (3), 5 passes, over decide()'s limit of 4, so a
  40-step UniPC template replayed all 40 steps (1,761 operations against 381 at 10). decide() now allows a head
  of up to 8 (12 with the tail; tail still at most 4): UniPC head 5, tail 2, 289 operations at 10 and 40 steps.
  CHECK (tools/plan_rules_check, "step loops"): every sampler and a ping-pong loop (period 2 by construction)
  traced on Meta into a graph pool at 10 and 40 steps; the replay's operations must not grow past 1.5x, and the
  skipping replay's plan must equal the trace that ran every pass exactly (compare_plans with 0 bytes over;
  a mutated skip, nonzero short by a period, fails it). All pass. To verify live: the next glucose round's
  denoise_base p99 at DPM++ 2M.
  Every stored template benchmarked after the fix (plan_eval_bench over the store, 257 files, warm): worst per
  op sdxl denoise_hires 1.66 ms, denoise_base 1.47, upscale rrdb 1.28, vae_decode 0.15, vae_encode 0.07,
  text_encode 0.06, tagger 0.05. The 1.66 ms hires key is an 8-step Heun hires pass that settles with period 2
  too but has a middle of 6 passes: three periods (the evidence a rise needs) are the whole middle, so nothing is
  left to skip; the cost is bounded by that length (1.76 ms with caches flushed), and a longer hires pass skips.
  Kept: three samples per phase stay required (two cannot tell a rise from a one-off).
  AUDIT 60 (Sonnet, 7f7f77fc + 66db5a80): no case under the full replay; period 1 unchanged. Fixed (e8e3a4bb):
  the test proved no period-2 path ran (now replay_cycled, a new EvaluationResult field and GET /plan
  replay_mean.cycled_passes, must be > 0 for the cycle stages), had no kept-at-P>1, period-3, nested or
  cross-count case (all added: compiled at 40 steps, evaluated at 40, 41, 80, each against a fresh trace exactly),
  and a loose ops bound (now: the 80-step replay at most 1.1x the 40-step one, and it must skip); count_class
  capped at 4 while a middle now reaches 14 passes before skipping: class 4 is now a middle too short to settle
  and 5 one the replay skips (both exact, by different paths, each verified by R3 before trusted); the history
  accessor written twice (back_of); stale comments. Three mutations of the period skip (kept copies a period
  short, nonzero of one phase, new slots of one phase) each fail the check.
  FOUND by the cross-count case and FIXED (e8e3a4bb, DECISION ESCAPE TAIL): a step loop whose tail decide()
  chose as 0 (Euler, DDIM, flow-match Euler: their last step is like the middle ones) was pinned to its traced
  step count, because its last pass's result is freed after the loop and a middle pass cannot be named from
  outside its loop (bound_free: "a middle pass's allocation freed from outside its loop"). Every such template
  served one step count (the SDXL Euler keys carried 4 variants each for it). Now bound_free records, per loop
  position, the tail that would hold each escaping pass among the last 4 (tail_need_), and the loops are decided
  again with at least that tail and every free bounded again until no tail grows (at most 4, so it ends); a tail
  pass is named from the end, so the free resolves at any count. Euler and DDIM: tail 1, every count; UniPC: tail
  4 (its history of three model outputs is freed after the loop). An escaping pass further back than 4 still
  pins (exact), as before. This is the epilogue of a software-pipelined loop holding the iterations whose values
  live out of the loop (Rau 1994, above; Lam 1988: live-out values are taken from the epilogue's copies).
  To verify live: round 35 adds an Euler job at two step counts of one size (the second answered by the first's
  variant).
  AUDIT 61 (Sonnet, e8e3a4bb): no HIGH. Fixed (388cb8cd): count class 5 lumped every skipping middle: now 4 (too
  short to settle at any period), 5 (some periods may skip), 6 (every period up to 4 may skip a whole period),
  read from settle_window, one function the replay and the classifier share; the class bits changed meaning, so
  the store format is 5 (a store is also per build hash, so an old one is never read: belt and braces); decide()
  searched twice when no tail was needed; the re-decide's bound described as it is (4 rounds a loop position at
  most; a need is never lowered and holds for every instance at its position; one that cannot be met falls back
  and pins, as before); the check now sweeps every count from the least served to 48 and 80 (exact each), adds
  "escape 4" (tail 4, every count) and "escape 5" (stays pinned), and reports no follow-on failure after a
  refusal; the step count is read by one function (sampler_steps) in the twelve samplers and the fused batch.
  The mutation runs of audit 60 were by hand (not a harness): recorded as such. compare_plans compares compute
  operations at 1e-9 relative (doubles), the byte fields exactly.
  ROUND 35 (build 39 = 388cb8cd, glucose idle, 12-17 18:10): 6/6 passed, 0 errors, 0 discards (DPM++ 2M at 30
  and 40 steps, UniPC 40, Heun hires, Euler 20 and 28). The store was empty (a new build hash), so every job's
  stage traced in full ("no variant yet" 14 for denoise_base); the startup pixel-ceiling probes answered from
  templates at 1.0-1.7 ms eval (denoise_base 1.27-1.72, denoise_hires 0.89-1.30); replay_mean.cycled_passes 3
  (denoise_base) and 6 (denoise_hires): the periodic settle working on real UNet replays. The two Euler jobs
  ran at once on the two cards (the card is in the key), so each was its key's first: the cross-count answer
  is proven by plan_rules_check (every count 8-48 and 80 exact) and is read live from prod traffic as R3 fills
  (8 verified step values a key). The outcome line now names a full trace's reason (6625a29c), so the next
  round and prod show each trace's cause.
  AUDIT 62 (Sonnet, 388cb8cd): no HIGH. Fixed (6625a29c): class 5 still held three replay paths (period 1
  only; 1-2; 1-3): the class is now 4 plus the settle periods that may skip a whole period at the middle's
  length (4-8), the seen sets 16-bit, store format 6; the escape stages now assert their structure (escape 4
  tail 4: the re-decide ran; escape 5 a middle yet pinned: the need past 4) and escape 5's exactness at 40;
  the four remaining step-count reads (pipeline.cpp img2img and hires) use sampler_steps; comments. Kept: a
  third and later class each cost one more verifying trace a key while R3 fills (a cost, not an error).
  AUDIT 63 (Sonnet, 6625a29c): nothing above LOW; count_class proven monotone (period P's condition implies
  every smaller one's, so classes 4-8 name distinct path sets) and trace_reason never stale. Fixed: a
  static_assert that the classes fit the 16-bit seen sets; the reason sanitised to one quoted field and
  bounded; the structural test checks fail a stage with no sampler_steps loop (not pass vacuously). Kept: the
  older long lines (the repository has no line limit).
  AUDIT 64 (Sonnet, e37e9aba): no defect; fixed its LOW and NIT (2470c513): the 400-byte bound cut at a
  UTF-8 character boundary, every control character a space.
  ROUND 36 (build 42 = 2470c513, glucose idle, 12-17 18:21): 20/20 passed, 0 errors, 0 discards. 20 sequential
  SDXL Euler jobs at 1024x1024, steps 12-50: ONE variant (1/1, compiled at 12 steps) answered every step count on
  both cards (DECISION ESCAPE TAIL verified live; before it each step count was its own variant), each answer
  R4-accepted by its verifying trace (verifying because the steps rose every job, so each lay past R3's verified
  range: the test's order, not a refusal). The outcome line's reason worked; its R3 count-class text named the
  loop's index as if a class (fixed: "loop count class C of loop L").
  MEASURED, NOT ACTED ON (owner 12-17: the 2 ms bar is mine, speed after the plan is complete): live eval_ms
  2.0-2.9 (p50 3.3 over 43 answers incl. startup probes, max 7.3) against 0.65 ms offline for the same stored
  template at 50 steps. Every phase is ~3.5x slower live (replay 1.87 vs 0.54 ms for the same operations).
  Cause reproduced offline: plan_eval_bench --idle 500 (the core idle 500 ms before each evaluation, as between a
  job's GPU work) gives 2.38 ms: the schedutil governor clocks an idle core down and C6 empties its caches, and a
  0.6 ms burst ends before the clock ramps. Not the allocator (jemalloc preloaded: 0.62 ms). Option for when
  speed is wanted: per-task utilisation clamping, sched_setattr SCHED_FLAG_UTIL_CLAMP_MIN = 1024 on the planning
  thread ("UCLAMP_MIN=1024 will ensure such tasks will always see the highest performance level when they start
  running", https://docs.kernel.org/scheduler/sched-util-clamp.html; raising needs CAP_SYS_NICE since 5.14
  unless under sched_util_clamp_min, glucose's is 1024: unprivileged works, tested): --idle 500 p50 2.33 -> 1.77
  ms, worst 2.28; the rest is the cold core (C6), which only a per-CPU PM QoS resume latency (root) or less
  work would address. The cost against a multi-second job is under 0.1%.

- [x] **A5** (build 119cb18f, 12-17 02:08, targeted sets plan_p1 25/25, h3_vae 2/2, sdxl_vae 12/12; 201
  execution-fit lines, 0 overdrafts) Open from that run, each investigated before the next build:
  (a) [fb-alloc] dev=0 spans quarantined at 02:08:34: "a required retirement fence could not be recorded";
  (b) templates still discarded "no template": sdxl text_encode 2, anima text_encode 2, moss hires_encode 2,
  moss vae_decode 10; (c) no [sdxl-cohort] execution line although cohort_base planned 3 times; (d) tagger:
  1,402 R3 "values" traces remain (range traces 762 -> 268); (e) evaluation p99 over the 2 ms bar with
  preparation excluded: SDXL denoise_base 3.63 ms (p50 3.31), Anima DiT 3.66, MOSS DiT 4.76, MOSS text
  4.28; under it: SDXL vae_decode p99 1.08 (628 answers), denoise_hires 2.81 (n=4, near), vae_encode 0.32,
  tagger 0.12, moss init latent 0.03. Preparation (reported apart now): denoise_base p50 75 ms (26),
  vae_decode 60 ms (17). Status: OPEN.
  (a) DIAGNOSED and FIXED: the 336 dev=0 quarantines came after "shutdown complete", in static destruction,
  at the first exit of a build with D1 (e67a9f09; the 01:55 exit was still the 20:37 build, none before it
  quarantined). D1's seat records (tagger_cache.cpp) were a namespace-scope map, made before main and so
  destroyed after the CUDA runtime's own exit teardown, still holding the tagger's prepared model through the
  seat plan; its device frees then could not record their fences. Now a function-local static made on first
  use (after CUDA), destroyed before the runtime as statics go in reverse construction order: the convention
  the other model holders follow. Verify: no quarantine at the next exit.
  (b) the discards by reason (run log): sdxl text_encode 2 "rule for aten::index: index other than one
  tensor on the first dimension" (clip_g.cpp's pooled row, last.index({batch_idx, eos_idx}): two index
  tensors); anima text_encode 2 "aten::repeat_interleave has no shape rule" (attention_plan.cpp's grouped
  K/V, repeat_interleave(heads / kv_heads, 1)); moss hires_encode 2 and vae_decode 10 "repeat flux2_* skipped
  N settled passes but its passes do not compile to one repeated middle". WRITTEN for the first two:
  plan_rules index is ATen's advanced indexing (TensorAdvancedIndexing.cpp: index tensors broadcast to B;
  adjacent ones replaced in place by B, apart ones B first then the unnamed dimensions; a mask, its size the
  data's, unsupported; a None item has no layout slot), and repeat_interleave (integer repeats: dim's size
  times r, or the flattened numel times r with no dim; a tensor of repeats only with output_size; a 0-d tensor
  along a dim unsupported). The MOSS repeat discards: the recorder (plan_access.cpp plan_repeat) skips once
  two passes in a row leave the Meta pool as they found it, but the compiler (plan_template.cpp decide) needs
  a middle of at least two passes with identical tokens (each allocation's formula, each free's reference,
  each operator's geometry) after at most four head passes (eight since 7f7f77fc), and refuses a skipped loop whose bodies serve
  only its recorded passes. The two criteria can disagree (flux2 resnet conv1 reads its input on demand:
  a pass may free what an earlier pass made). WRITTEN: the refusal names its cause: with no middle, which
  recorded passes repeat their predecessor and the record where the first that does not parts from it; when
  pinned, the free that pinned it (its maker, the pass it was made in and freed in, which rule). The next
  run says which, and the fix follows from it.
  (c) EXPLAINED (by design, not a defect): the cohort formed (17, 18, 19 at width 3 on cuda 0) but its
  composite plan was not built at that width, so placement narrowed it (scheduler_driver: a composite's
  unbuilt key is built by a worker, never on the scheduler thread, while the members run at width one: no
  accepted work waits) and the members ran alone (their own execution-fit lines; none owned by the
  composite). The set has one wave at that size, so it never reached the built plan. Proof that a built
  cohort executes: tools/testset/target_cohort.ini (the 4 cohort-base and 4 cohort-hires jobs), run twice
  back to back; the second run's log must show an execution-fit line owned by "~sdxl-cohort".
  AUDIT 17 (12-17, Sonnet; 836de25d, dd9b7718, a1e45348, 15798d47), fixed: MEDIUM repeat_interleave's
  repeats-only overload (2 arguments: an integer at 1 is output_size) took for a self overload: the rule now
  requires the self overloads' 4 arguments; LOW the seat records' release no longer rests on static order:
  main's teardown calls release_tagger_seats (after every stage has stopped, before the deferred releases
  settle); LOW a refusal naming the last record where one pass ends first says "its end"; LOW GET /plan lists
  ops whose keys are held but were never asked since the start; NITs: "freed outside the loop", one recorded
  pass. Already fixed before the report: marks collected only for a refusal (c502fe15). Kept: broadcast over
  one index shape may record a size-1 guard for a derived size (correct; it only makes templates stricter).
  AUDIT 18 (11b8e327): no HIGH/MEDIUM. Fixed (7dfaa6d3): the seat release catches a lock error; "too few to
  compare" for a loop of one recorded pass; GET /plan ops sorted. To verify at the next exit: whether the
  release frees the device copy (other owners of the prepared tagger may hold it; no quarantine line).
  ROUND 3 (build c502fe15 + part of 11b8e327, 02:26; target_cohort twice 8/8 and 8/8, plan_p1 25/25, 0
  overdrafts). (c) PROVEN: the second cohort runs executed built composites on cuda 0 (widths 3, 2, 3; each
  "~sdxl-cohort" execution-fit, durable peak 0: the resident UNet shared). (a) the 336 quarantines at the
  restart were the OLD process's exit (119cb18f): the fix is judged at the next exit. (b) index and
  repeat_interleave refusals gone; the next unruled operators surfaced: aten::isinf (sdxl text_encode) and
  aten::nan_to_num_ (anima text_encode); MOSS: every recorded pass parts from the one before at its first
  record, an allocation's formula ("NNNNNN": the strip sizes' formulas differ per pass). (d) DIAGNOSED, my
  first reorder wrong: GET /plan showed the tagger has 3 keys of 1 variant each, so not variants. A side of
  1 is a key count (PlanRequest::size, S3): (1, v), (v, 1) and both >= 2 are three keys. The first block
  (other side 1) covered only the first two; in the third, row 2 held the height at one value seen while
  the width ran, failing R3's values check every grid of rows 2 to 9. FIX WRITTEN: each key spread first,
  the third with the other side 2 (values over [2, min(side, maxseq / 2)]): about 48 traces.
  (b, next) WRITTEN: isinf, isnan, isfinite and nan_to_num_ ruled elementwise (attention_plan.cpp's
  probabilities.nan_to_num_, pipeline.cpp's at::isinf). MOSS: a refusal's parting allocations now show their
  formulas (the strip read sizes, (pass x E + E + 1) - (pass x E - 1) with E the strip formula, combine
  like terms, so the parting formula is to be read, not guessed).
  (e) A perf profile of the whole daemon over plan_p1 (4999 Hz, 54 MB) cannot see the evaluations (a dozen
  of 3 ms: the replay and simulation are hundredths of a percent), so WRITTEN: the answering variant's
  evaluation by phase (values and guards, library uses without preparation, replay, plans) as each op's
  mean on GET /plan; `answered` beyond their sum is variants tried that did not apply. Candidates to read
  against it: prepare_use per use (a string and two vectors built per lookup, hundreds of uses in a UNet),
  the plan phase (each draft's plan copied with its operator plans, then cleared; attach per use).
  FOUND by that profile, FIXED: planner::percentile was 2.2% of the daemon's CPU, more than every plan
  function together: ProfileStore::max_feasible_pixels (the dispatcher's measured pixel ceiling, asked per
  family per status) copied and sorted every series' 1,024-sample ring per call. Now each snapshot is
  sealed before it is published (pixel_profiles.cpp: one sort per changed series), and lookups read the
  figures; an unsealed series (the tools) is summarised on the spot, the same figures. (With the sort inlined beside
  it, std::__introsort_loop on uint64 at 5.7%, it was about 8% of the daemon's CPU.) Also FOUND and FIXED:
  libc's _dl_addr at 3.2%: plan_trace.cpp stable_site ran dladdr for every guard a trace records; now
  remembered per thread (a few thousand code addresses, in modules never unloaded). The rest of the profile
  is model loading (kernel copies, memcg charge, ZFS decompression) and shares under 0.6%.
  AUDIT 19 (7dfaa6d3..381af332): no HIGH/MEDIUM. Fixed: the uses phase subtracts only the answering
  variant's own preparation; a refusal renders the formula of the one record it names only; the sweep's
  comment states that a side under 9 cannot give R3 eight values (its key traces every grid; side is at
  least 9 for an edge limit of 144 px or more). Kept: the site cache per thread (plan workers are long-lived;
  nothing in the tree dlcloses).
  ROUND 4 (build f5463963, 02:43; plan_p1 25/25, 0 overdrafts). (a) VERIFIED: 0 quarantines at the exit of
  the first binary with the fix. (d) VERIFIED: the tagger's sweep took 32 full traces (was 1,674) and 602 ms
  (was 1,736). (b) anima text_encode no longer refused (nan_to_num_); sdxl text_encode: "R2: allocation made
  by aten::resize_ inside aten::isinf is no output's storage" (isinf is a composite, abs then eq, with a
  temporary between): FIXED by making isinf, isnan and isfinite transparent (their children are ruled).
  MOSS: the formulas show it: a strip's size held 1 + 6F + (-1)(-1 + 4F) in one pass and 1 + 4F + (-1)(-1 +
  2F) in the next: the pool never distributed a constant over a sum, so 6F - 4F never combined. FIXED in
  ExprPool::build_mul: a constant times one sum is distributed (operands copied first: interning may move
  the pool's storage), so a difference of sums combines like terms; a product of a sum with symbols is not
  expanded. Templates are per build hash (§8): no stored template is invalidated.
  (e) the phases (mean ms, answering variant): replay dominates: SDXL denoise_base vg 0.08, uses 1.25,
  replay 3.56, plans 0.14; Anima DiT uses 0.70, replay 2.47; Anima text uses 1.13, replay 11.80; MOSS DiT
  uses 1.68, replay 2.24; MOSS text replay 2.34; SDXL VAE decode replay 0.34; tagger 0.08. FIXED (written):
  the replay made four heap allocations an event (a std::vector of passes for each key, another of loops,
  a node of a std::unordered_map, a key vector for each free) and found a reference's loop by scanning its
  body: now the passes and loops are boost::container::small_vector (six levels inline), the live set
  boost::unordered_flat_map (open addressing, Boost 1.81+; the fleet: 1.90, carbohydrate 1.83; Boost.Unordered
  docs' benchmarks and J. M. Lopez Munoz, "Inside boost::unordered_flat_map", bannalia.blogspot.com 2022:
  2-3x std::unordered_map on insert, find and erase), and each body's loops indexed once. The uses phase's
  operator cache key holds its geometry and flags inline (two heap allocations a lookup). NEXT if still
  over: no transformer layer stack is a plan repeat (the Anima text encoder's 28 layers replay every event);
  layers as repeats need passes proven alike (a LoRA on some layers makes them differ, and the recorder's
  settle test, the Meta pool's state, would skip unlike passes: the same disagreement MOSS showed), so it
  is designed only if the measurement after these fixes requires it.
  AUDIT 20 (f5463963, 0ecb0c09): MEDIUM fixed: isfinite made transparent exposes its own children,
  (self == self).__iand__(abs(self) != inf), and __iand__ / bitwise_and_ had no rule: the bitwise family
  (and, or, xor, not; __and__, __or__, __iand__, __ior__; the in-place forms) is now ruled elementwise.
  LOW fixed: each body's loops indexed in one flat array (two allocations an evaluation, not one a body).
  Kept: the flat live set iterates all its groups in capture and skip (sorted after: no change of result);
  the operator cache key's inline storage (about 2 MB a kind at the 4,096-entry cap).
  ROUND 5 (build 0ecb0c09, 02:58; plan_p1 25/25; 0 errors, 0 overdrafts, 0 quarantines; NO template
  discarded anywhere: the MOSS VAE and hires-encode strip loops compile (constants distributed over sums),
  SDXL text_encode templated at 0.99 ms). (b) VERIFIED. (e) replay fell 30-50% (SDXL denoise_base 3.56 ->
  2.34 ms, MOSS text 2.34 -> 1.20, Anima DiT 2.47 -> 1.72, SDXL VAE decode 0.34 -> 0.16; about 77 ns an
  event now, near what this replay can do) but the uses phase stays 0.4-1.8 ms. Still over 2 ms:
  denoise_base p50 2.12 p99 9.28 (n=6: p99 is the maximum, one cold first evaluation), MOSS DiT 3.3-4.3,
  Anima DiT 3.0, MOSS text p99 2.35. WRITTEN: each distinct use (kind, geometry expressions, flags: the
  expressions hash-consed) prepared once an evaluation (PlanVariant::index_uses, made at compile and at the
  store's decode, not stored): a UNet's head, middle and tail step bodies repeat theirs (round 5's figures
  are from before it).
  AUDIT 21 (694c26ff, f97ad063): MEDIUM fixed: inplace_name took any trailing underscore for in-place, so
  aten::__and__ / __or__ (new tensors) got self's layout: a Python dunder is in-place only as __i...__.
  LOW fixed: the bitwise family completed (xor, not, the shifts; their dunders and in-place forms).
  AUDIT 22 (5df17442): no HIGH/MEDIUM; the classification changes exactly the five out-of-place dunders.
  Kept: inplace_name also accepts an unprefixed name (every caller passes aten::); a Scalar-first shift
  rests on tensor_shapes skipping scalars, as every Scalar-first elementwise op does.
  ROUND 6 (build f97ad063, 03:20; plan_p1 25/25 and target_eval 16/16; 0 errors, overdrafts, quarantines,
  template discards). The uses phase fell 3-10x with each distinct use prepared once (SDXL denoise_base
  1.74 -> 0.33-0.59 ms, MOSS DiT 1.76 -> 0.17, MOSS text 0.75 -> 0.05). The replay is now nearly all of
  what is left: SDXL denoise_base (n=37) p50 3.31 p99 9.83 ms with replay 2.52; Anima text 6.5 (replay
  5.39); Anima DiT 3.4 (replay 2.39); MOSS DiT p99 1.69, MOSS text p99 1.49, SDXL hires p99 3.27, VAE decode
  p99 0.55, tagger p99 0.09. The 2 ms bar is met by MOSS, the VAEs and the tagger, not by the SDXL UNet or
  Anima. NEXT: a profile of the replay under target_eval (perf, 9,999 Hz) to find where its time goes
  before changing it.
  PROFILE 1 (perf -F 9999 over the daemon, target_eval again, 166K samples): the repeat run's SDXL
  evaluations were memo answers (denoise_base +1), so the replay was barely sampled (VAE decode's 275
  evaluations: about 150 samples, 15 ms). It found instead store::encode_variant at 2,303 samples (230
  ms of the writer thread): a key is saved again at every verification it gains, and every save re-encoded
  every variant. FIXED (written): the writer encodes a variant once (variants are immutable after compile;
  a cache by address, checked by weak_ptr, pruned of dead variants). PROFILE 2 runs 16 unseen SDXL sizes
  so the UNet's replay is what is sampled.
  AUDIT 23 (06feab12, 150802d9): no HIGH/MEDIUM. The cache's exit-time destruction (the detached writer
  outliving statics) was fixed in 150802d9; LOW fixed: the store's own mutex, directory and hash were
  ordinary statics the writer reads at exit too: now never destroyed alike. Kept: the cache holds one
  encoding per live stored variant (what the store writes anyway), dead ones until the next prune (at most
  twice the live set).
  PROFILES 2-3: perf -p samples only the threads alive when it attaches, and plan evaluations run on job
  threads made later: profile 2 (16 unseen SDXL sizes, 34 UNet evaluations answered) sampled no replay at
  all, and encode_variant again at 4,196 samples (420 ms: the fix above). perf -a needs root (paranoid 1):
  run under sudo.
  PROFILE 4 (sudo perf -a, 16 unseen SDXL sizes; then LBR call graphs on a fifth set): the replay's own
  CPU is run_body 41%, PoolSimulation release 17% and allocate 14%, the live-set free 15%, evaluate 10%:
  no single hot spot left at about 77 ns an event. malloc/free/memmove are the model forwards' (the
  traces), not the replay's. So an evaluation costs (events a pass) x (passes replayed), and the passes are
  the cause: the SDXL denoise trace runs the WHOLE sampler on Meta (sdxl_denoise_metadata_forward ->
  sdxl_generate_impl), and no sampler's step loop was a repeat, so a template replays every step: the 4-step
  test jobs gave 2.5 ms; prod's 25-30 steps would give 15-20 ms an evaluation, and every full trace runs
  every step through the UNet on Meta.
  DECISION (12-17), revisiting 12-16's "Revisit when the samplers' loops are plan_repeat": every sampler's
  step loop is a plan repeat (the 11 k-diffusion loops in sampler.cpp, used by SDXL, Anima, MOSS, Z-Image,
  LTX and H3, and flow_match_sampler's Euler). Kind Kept: a recording trace runs every step (its settle test
  watches the Meta pool, not a sampler's CPU state such as a cache rail's counter, so skipping steps in the
  recording is not proven sound; a recording's cost is unchanged), and the template compiler's decide()
  proves the middle: the first and last steps' branches (churn band, the zero last sigma, a multistep
  sampler's warm-up) fall in the head and tail (head at most 8 since 7f7f77fc: warm-up plus history reach; tail at most 4), and steps that never repeat (DeepCache's
  alternating passes) compile exact, every pass its own body, as before. The replay then runs the head, two
  middle passes and the tail and extrapolates the settled middle (same_shape/same_rise), so a 30-step
  template replays about 10 steps. This is loop peeling as tracing JITs do it: a peeled first iteration,
  then a steady-state body (Bolz, Cuni, Fijalkowski, Leuschel, Pedroni, Rigo, "Allocation removal by partial
  evaluation in a tracing JIT", PEPM 2011; LuaJIT's loop optimisation), here with the steady state proven
  per trace rather than assumed. Static planning of repeated forwards is established (Levental, "Memory
  Planning for Deep Neural Networks", arXiv:2203.00448), but per-step sameness across denoising iterations
  is not guaranteed in general (diffusion accelerator studies note iteration-dependent activation
  behaviour), which is why sameness is proven by decide() per trace. Steps stay a key field. Real execution
  is unchanged (no trace: every pass runs; `continue` became `return` in the lambda bodies).
  TEST (next build): target_steps (8 SDXL jobs, 20-30 steps, Euler A, DPM++ 2M, DPM++ 2S a, DDIM, Heun)
  for templates compiled with a middle, the evaluation time at prod step counts, and 0 discards.
  AUDIT 24 (57ec2438): no HIGH. LOW fixed: three step loops were left flat: UniPC's (sampler.cpp; steps
  from 1, a history of up to three model outputs), LTX's own (ltx_pipeline.cpp, FBCache's step set per
  pass) and H3's hand-written Euler / RES 2M (minimax_h3_pipeline.cpp): now repeats alike, so every
  sampler step loop in the engine is one. Correction: a 30-step template replays the head (at most 8 since 7f7f77fc), two
  middle passes and the tail (at most 4): 4-10 passes. Watched: inner repeats nested in a step loop share
  one structural position, so a pin on one step's inner loop pins it for every step (a pinned Kept loop is
  exact; only a pinned loop with skipped passes is refused, and only InPlace loops skip).
  AUDIT 25 (943b4534): no HIGH. MEDIUM fixed: the fused SDXL cohort batch's EulerA loop
  (generate_batch_no_decode, traced by the cohort plan) was still flat: now a repeat. The "every step loop"
  claim now holds for every family on templates; Flux2 (not a plan family) and the trainer's preview
  samplers keep plain loops. Wording corrected: plan_repeat's Kept kind never skips a pass; the saving is
  the template's (decide() stores the alike middle once; the replay runs the head, at most 8 since 7f7f77fc, two (or 3P at period P) middle
  passes, and the tail, at most 4); the eleven copies of that explanation in sampler.cpp became one
  ("Step loops"), the other loops pointing to it.
  AUDIT 26 (8999572e, the audit-25 fix): no HIGH/MEDIUM; LOW fixed: "Step loops" said the replay runs the
  middle once: it runs two middle passes and counts the rest.
  ROUND 8 (build 8999572e, 03:40; plan_p1 25/25, target_steps_eval 17/17 (16 SDXL sizes at 25 steps and an
  LTX job), h3_vae 2/2; 0 errors, overdrafts, quarantines, template discards). The step repeats work: SDXL
  denoise replay at 25 steps 3.75 ms mean (about 4.7 passes of the 2-step jobs' 0.79 ms each, where 25
  flat steps would be about 20 ms), p50 5.2, p99 12.9 (n=33). Still over 2 ms, and now the per-pass cost
  is the UNet's own event count; and the text encoders: Anima text 11.7 ms, LTX text 12.3 ms (a layer
  stack replayed layer by layer). Also measured: the [plan] line's wall time for a templated answer is
  about 115 ms for the SDXL denoise and 72 ms for the VAE decode, almost all the operator PREPARATION of a
  new size's convolutions (cuDNN execution plans: denoise_base preparation p50 117 ms, vae_decode 75 ms),
  which the evaluation figures exclude by design (§12: preparation is reported apart) and which the job's
  own run reuses (the operator cache keeps the prepared plans: LruMap, 4,096 a kind).
  DECISION (12-17): every layer stack is a plan repeat too, through ONE shared runner. The duplication
  search found the same two-way code at eleven sites ("if (session) session->run(begin, end, f); else for
  (i = begin; i < end; ++i) f(i);": CLIP-L, CLIP-G, the Anima DiT, the MOSS DiT three times, the SDXL UNet,
  the SDXL VAE twice, the Anima VAE twice), and the Qwen3 encoder's own prefetching loop copied three times
  over with a resident twin each (six loops). Now: run_blocks(session, begin, end, forward)
  (block_prefetcher.hpp) is the one runner, a plan repeat (Kept) both resident and streamed
  (StreamedBlockSequence::run's loop is the repeat); the eleven sites call it; Qwen3ModelImpl::run_layers_
  is the one Qwen3 stack loop (resident or prefetched) its three encodes share; the SDXL UNet's transformer
  blocks, the Anima LLM adapter's blocks, the H3 DiT's resident blocks, the H3 vision encoder's blocks,
  the LTX DiT's blocks (resident, streamed and the connector's) and Gemma 3's layers run through
  run_blocks. Sound as the step loops are: every block is recorded and decide() proves the alike middle
  (a layer with its own LoRA, a DeepStack harvest layer, Gemma's global layers among sliding ones keep
  their own bodies or make the stack exact). Left flat, listed: H3's streamed block loop (its First-Block
  Cache breaks out after block 0: a repeat cannot break; the resident path is the planned one), the S3
  (Z-Image) DiT (not on Glucose), Flux2, the trainer's previews, the tagger towers (already 0.09 ms).
  TEST (next build): plan_p1, target_steps_eval and h3_vae: evaluation times of the SDXL denoise, the text
  encoders (Anima, MOSS, LTX, CLIP) and the DiTs; 0 discards.
  AUDIT 27 (f82fa30d): HIGH fixed (the build caught it too): MOSS's local lambda named run_blocks
  shadowed the function (renamed run_range). MEDIUM fixed: stacks missed by the first sweep now run through
  run_blocks: the Qwen3.5 text encoder (MOSS's), the MOSS text embedder, the H3 VAE's down levels and its
  decoder transformer, both Hydra 3.5 stacks, JTP-3's blocks and BiRefNet's Swin stages. Left flat after
  the second sweep: H3's streamed DiT loop (breaks after block 0), Flux2's DiT and VAE and the S3 DiT (no
  family on templates), the trainer's previews. Noted: a streamed stack's last `lookahead` passes issue
  no prefetch, so a depth over 4 (the tail's limit) compiles that stack exact (WRONG, corrected 12-18:
  no trace runs a streamed stack, the ring is priced by arithmetic; plan-missed-items 2.5a); the replay's inline six
  levels hold today's deepest nesting (steps > UNet blocks > transformer blocks > chunks).
  CLOSED as a marker (owner 12-18: a trace's own cost is fine as it is; what remains is the cold cost on
  the job's path, the OPEN item below, now plan-missed-items-2026-12-18.md item 2.4). 12-17, owner asked:
  the SDXL denoise TRACE cost. Round 8, Glucose: a trace at 2-4 steps takes
  150-200 ms; at 25 steps 1.17-1.40 s, and every template+verify answer at 25 steps the same (1.16-1.38 s,
  16 sizes x 2 cards), because both record all 25 steps (Kept). The old planner: 9,133 s over 101,576
  builds on Sucrose (about 90 ms each; one forward, and paid on every job). The new cost is paid per key
  and per verified size, then 2-5 ms; but a recording that grows with the step count, and verification
  traces at that price on each of a key's first sizes, are to be cut. To research: stop recording a Kept
  repeat once its middle is proven (the passes after it priced from the proof, not run through the
  recorder), and whether a verify answer can check against a shorter trace.
  FOUND (12-17): what a key costs, measured (4 new sizes, 25 steps, one key, Glucose): the first new size
  a template+verify (1.22 s a card), the next three answered from the template (106-116 ms, all of it the
  new size's cuDNN preparation, which the job reuses). Verification (R3, plan_cache.cpp r3_missing) traces
  until every symbol has 8 verified values and the asked value lies inside the verified range; a key's
  first ~8 sizes pay it, then never again (the store keeps it across restarts). So the cost to cut is the
  recording of a step loop: 25 Meta UNet forwards at about 45 ms each.
  MEASURED (12-17, round 26, build 26, fresh build hash so every key cold): plan-build per stage 0.22-1.02 s on
  a key's first sizes (sdxl_vae_decode_final 0.75-0.88 s: 21-29 traces of ~30-55 ms, one per tile and batch
  alternative, all R3 verification; 491 traced against 183 template answers in the 2-minute window, the
  template share growing as sizes verify); template evaluation p50 0.17 ms, p99 2.3 ms. The cold cost is per
  key and per build hash (each deploy re-verifies; §8 keeps it across restarts of one build). OPEN (perf,
  after release by ruling 3): a stage's verification traces of its independent alternatives run one after
  another on one thread; they can run on the plan pool's threads together, and the next stage of a running
  job can be planned ahead from its request-derived input shapes (the training segments' ahead replay,
  extended), which would take the cold cost off the job's path entirely.
  WHY every step is recorded (the owner asked): the settle test (plan_repeat, plan_access.cpp) compares the
  Meta pool only; a step's allocations can also follow CPU state the pool does not show (a multistep
  sampler's history, the zero last sigma, a churn band, a cache rail's position, a scheduled prompt's
  switch), so skipping steps was not proven sound. RESEARCH: TensorRT-LLM VisualGen captures a denoiser's
  CUDA graph once per key of shapes PLUS model-declared key parts ("two forwards with the same shapes but
  different graph-visible behaviour must not share a graph") and replays it for every later matching step
  (https://nvidia.github.io/TensorRT-LLM/latest/visual-gen/features/cuda-graph.html); PyTorch's while_loop
  / scan higher-order operators trace a loop body once as a function of its declared carried state, never
  unrolled (https://docs.pytorch.org/docs/main/higher_order_ops/while_loop.html); tracing JITs guard what a
  trace read (Bolz et al. 2011, above).
  DECISION (12-17): a step loop DECLARES each pass's class: a value naming everything about the pass's
  position its allocations may follow beyond the Meta pool (first/last, zero sigmas, history depth, churn,
  the cache rail's decision, the scheduled prompt in force). plan_repeat takes it (an optional pass_class
  function, cheap, CPU only). A recording may then skip passes of a Kept repeat as it skips an InPlace
  one, under one more condition: the settled pass and EVERY pass to be skipped (up to the 4-pass tail) are
  of one class, which the recorder checks before skipping (a loop whose classes alternate, DeepCache's,
  runs every pass, as now). The backstop: a check trace (template+check, R4) records every pass, never
  skipping, so a class that left something out shows as a mismatch and the key is quarantined (§R4).
  Expected: a 25-step trace records about 7 steps (head, two settled, tail), near the 2-4 step cost.
  DECISION (12-17): steps leave the key. With the step loop a repeat whose count is a formula, the step
  count is a symbol like the sizes: one template covers every step count of a sampler and schedule. To
  settle in the implementation: the scheduled prompt's switch step and img2img's truncated count are
  formulas of the steps symbol, or stay key fields where they are not.
  REVISED (12-17, owner asked whether it is the best design and what recording every step gave): the
  pass-class DECISION above is withdrawn as the first step. Recording every step proves the alike middle
  from what ran; a declared class is a second description beside the code, which drifts when a sampler
  or a denoise changes, and its backstop (a check trace) is sampled, so a wrong class serves wrong plans
  until caught: slower-but-proven beats faster-but-asserted (the owner's rule: never fall back silently,
  never guess). And the cost is bounded: about 8 traces a key (R3), about 10 s over its life, kept on disk.
  ORDER now: (1) steps leave the key (one template for every step count: far fewer keys, no contract);
  (2) the recording's per-step cost (a Meta UNet forward about 45 ms), every step still recorded, general
  to every family; (3) only if (2) leaves too much: step skipping sound by construction (each sampler
  step split into decide(i), its scalar choices, and run(i, choices), so the class IS the code's own
  decisions, gated on a denoise proven per-step uniform), with check traces recording every pass.
  (1) DONE in code (12-17): fb::PlanRepeatCount (plan_access.hpp) binds a named repeat's count to a symbol;
  plan_repeat takes it when its traced value equals the loop's own count, and otherwise FAILS the trace
  (exact tier, the reason counted), so a wrongly counted loop never takes a symbol silently. SDXL's denoise
  declares "steps" a symbol (plan_request.size) and binds "sampler_steps" to it in its trace, except where a
  pass's behaviour follows the step count itself: the hires pass and img2img (a truncated schedule), a
  scheduled or composable prompt (its switch step), DDIM (its own discretisation: range(0, 1000, 1000 //
  steps) gives a pass count that is not the step count), and (AUDIT 28) DeepCache, the SDE samplers and the
  INI's always-stream. The cohort's base pass alike (its fusion gate already requires Euler A, no DeepCache,
  no img2img, no advanced prompt, no streaming). What keeps it sound: passes whose behaviour follows their
  place from the loop's start or end fall in its head or tail (decide() proves them per trace; UniPC's
  warm-up orders and lower_order_final ramp are both); a step pattern inside the middle is kept out of the
  symbol (DeepCache keeps steps a key field);
  R3 verifies 8 step counts and the asked count inside the verified range before a template answers alone.
  Sigmas live on the CPU (build_sigmas_for_sampler(..., kCPU)), so no device allocation follows the count.
  Kept as key fields, with the reason: MOSS (its CFG interval guides a fraction band of the steps, which
  moves with the count: denoise_forwards), H3 (FBCache's warm-up and final rails, its zero-sigma pattern
  keyed per position), LTX (its per-step branch pattern keyed per position: sample_dit), Anima (its steps
  keyed with its prompt schedules: to examine whether a plain prompt's steps can be a symbol).
  AUDIT 28 (90029c6a, b125c378): no HIGH; 90029c6a clean. MEDIUM fixed: the INI's always-stream
  alternative stores its uploads per forward as a plain sum over the traced steps (unet.cpp
  planned_upload_bytes), so streamed keys keep steps a key field. LOW fixed: DeepCache (cache_interval > 1)
  keeps steps a key field: its refresh passes (step % interval) can land in a short trace's head or tail and
  fit a false middle, and an exact loop answers one count, so each step count would spend one of the
  key's 8 variants (the ninth discards the template); the SDE samplers (DPM++ SDE, DPM++ 2M SDE) too, their
  Brownian tree's allocations following each step's sigma pair (PLAUSIBLE; kept out rather than risked).
  Corrected above: an exact loop pins the count only where decide() finds no coincidental fit. Not
  applicable: a non-positive step count (the HTTP layer refuses steps <= 0). NIT fixed: the samplers'
  "(the step count: a key field)" comments.
  TEST (round 9): SDXL keys at 20, 25 and 30 steps share one template (keys count), verify traces stop
  after 8 step counts; 0 discards.
  ROUND 9 (build f0a8c07b, 12-17 03:56; steps variety 10/10 (one 1024x1024 key at 10 step counts from 20
  to 40), plan_p1 25/25, target_steps_eval 17/17, h3_vae 2/2; 0 errors, 0 overdrafts, quarantines and
  discards). Layer stacks as repeats (f82fa30d, 90029c6a), answered evaluation, round 8 -> 9: Anima text
  encode 11.66 -> 4.14 ms, Anima DiT 1.99 -> 0.90, MOSS DiT 2.08 -> 1.56, SDXL text encode 0.65 -> 0.36;
  unchanged: LTX text encode 12.8 ms (Gemma 3's every-sixth global layer: no two alike layers in a row, so
  the stack compiles exact); MOSS text encode 1.52 -> 1.93 (n=2, noise level). Steps as a symbol: SDXL's
  denoise_base keys 8 -> 6 across more jobs; the 10 step counts shared one key, each verified (R3 wants 8
  values; the 9th and 10th were inside the verified range and verified again only for the range rule).
  NOT MET: SDXL denoise answered p50 5.17 ms, p99 22.75 ms (the 40-step answer). The replay settles a
  loop after three alike middle passes (run_loop: window = max(3, reach + 2), same_shape and same_rise),
  about 0.8 ms a UNet pass: head (<= 4; <= 8 since 7f7f77fc) + 3 (3P at period P, 66db5a80) + tail (<= 4) passes at best, and the 40-step answer replayed
  about 27 (its middle passes' allocator states not yet alike: the pool still growing). The startup
  pixel-ceiling probes trace at the asking job's step count (850-1100 ms at 20 steps; not a regression).
  Profile (perf -a, matching binary): ExprPool interning 2.3% of the burrow's CPU (node-based
  std::unordered_map) and ExprPool::atom 0.9% (a linear search over the atoms: quadratic in a trace's
  atoms): fixed in code (boost::unordered_flat_map intern table, an atom index), not yet measured.
  OPEN, the 2 ms bar for a stepped denoise (next): the replay's cost is passes x per-pass cost; both are
  to come down: (a) why the middle does not settle within a few passes at 40 steps; (b) whether the skip
  can follow from the compile-time proof (decide() proved the middle bodies identical) without
  simulating three passes per loop level; (c) the per-pass cost of a UNet forward's replay. And the LTX
  text encoder: a repeat over Gemma's 6-layer periods (alike), not its layers.
  IN CODE (12-17, for round 10): Gemma 3's stack runs as a repeat of its attention periods (5 sliding +
  1 full), the remainder a repeat of its own. GET /plan reports each op's replay work (replay_mean:
  bodies run, their operations, passes counted unrun), so the stepped-denoise replay's cost is measured
  as passes x operations, not guessed. AUDIT 30 (ExprPool): no HIGH/MEDIUM; LOW fixed (an atom indexed
  only after it is appended); NITs fixed (an unused include, the include order).
  AUDIT 31 (fbc7d71b): no HIGH/MEDIUM; fixed: the periods' guard the layers' own modulus lacks (dropped), an
  empty remainder repeat (skipped), the counters' units said. BUILD NOTE: the S1 size-read check
  (tools/plan_size_check, clang-query) flagged gemma3_encoder.cpp's long-standing TORCH_CHECK reads once an
  #include <algorithm> preceded the ATen headers; without it the check passes (the include was not needed).
  ROUND 10 (build 1ae29cc4; steps variety 10/10, one LTX job 1/1; 0 errors, discards): SDXL denoise_base
  answered p50 10.1 ms, p99 13.9 (n=22, the step-count jobs: 20-40 steps) -- replay 7.1 ms of it, running
  287 bodies and 24,149 program operations an evaluation and counting 195 passes unrun: about 0.3 us an
  operation, settle captures included. Next: where the replay's time goes per operation (perf, the replay's
  own frames), then the cuts. The LTX job's text encode was a fresh trace (Gemma's new period repeat: a new
  template), so its evaluation time awaits a second LTX prompt.
  PROFILE (round 10, the replay's own samples under PlanVariant::evaluate, 857): 12% memmove (the pool
  simulation's free list, one sorted entry a slot: every best-fit reuse and every free shifted it), ~25%
  scanning the whole live set (flat-map iteration and made_in: every middle pass of every loop level
  captured its state by walking every live instance), the rest the operations themselves (site sizes
  evaluated, the live table's lookups, the bounds searches). CUTS (in code, round 11): the free list as
  runs of equal sizes (PoolSimulation::free_runs: a model repeats a few dozen sizes; equal runs, equal
  lists, so the settle test compares runs); each open loop keeps the keys of what its current run made
  (survivors join the parent's list when it ends), so a capture and a skip read those, not every live
  instance (Replay::made_, compacted lazily). Precedent for replaying an allocator over a recorded event
  sequence: xMem (arXiv:2510.21048) replays a chronological memory event stream through a simulated
  two-level allocator to estimate peak GPU memory; ours adds the settle-and-extrapolate over proven loops.
  AUDIT 32 (a03ef2c9): no HIGH/MEDIUM; both changes proven result-identical (runs canonical: equal runs,
  equal lists; made_[d] after compaction is exactly the live set made_in selects). Fixed (086f1406): a
  capture or skip finding a freed key, or a skipped pass's key colliding, throws rather than dereferencing.
  Open from it: kept-heavy loops pay a hash per kept key per middle pass (judged by the numbers below).
  ROUND 11 (build a03ef2c9; 8 SDXL jobs at new sizes and step counts 1/1, 2 LTX 1/1; 0 errors, discards):
  SDXL denoise_base answered p50 4.14 ms (round 10: 10.1), replay 3.90 ms (7.13) for the same work
  (285 bodies, 24,032 operations, 193 passes unrun): 0.16 us an operation. denoise_hires p50 2.65 ms
  (3.09). The LTX text encode is STILL unmeasured: both LTX jobs ran at once, on both cards, so each
  traced afresh (no variant yet x4); the measure needs one LTX job after another has finished.
  PROFILE (round 11, 1281 replay samples): the 64-bit divide of site_bytes' alignment rounding 8% (now a
  shift: every alignment is a power of two, 78b040e4, floor_div/floor_mod's power-of-two path, exact for
  negatives: an arithmetic shift floors); the instance keys' small vectors (built, moved, destroyed: about 6%);
  the live table's probes (about 5%); free-run searches (4%); the rest spread thin. The audit's kept-heavy
  note fixed by making the capture compact the loop's list in its own walk (b2913b85: one lookup a key).
  Below these, the replay's cost is its operation count: 24k operations an SDXL denoise evaluation, most of
  them the steps loop's head, window and tail passes each running its blocks in full (their own loops
  settling inside). The next lever, if round 12 stays above the bar, is fewer operations, not cheaper ones:
  an inner loop entered again with the same entry state (up to the rises a settled outer loop proves) can
  reuse its last run's transition instead of replaying it (the (3) of the step-class REVISED order).
  AUDIT 33 (78b040e4, b2913b85): no HIGH/MEDIUM/LOW; the shift and mask proven exact for every int64 (C++20
  defines a negative right shift as arithmetic; INT64_MIN, b=1 and b=2^62 checked), every caller reads the
  result only; the in-place compaction proven, the end-of-loop compact still needed (non-middle passes).
  ROUND 12 (build b2913b85; 8 SDXL 1/1, two LTX jobs one after the other 1/1 each; 0 errors, discards):
  SDXL denoise_base p50 4.14 ms, replay 3.46 (3.90), the same 24,032 operations; hires p50 2.35 (2.65).
  LTX text encode MEASURED at last: answered p50 11.9 ms, replay 10.4, 54,100 operations in 55 bodies --
  the Gemma period repeat has 8 passes, too few for head + settle window + tail to skip any, so every
  period runs in full (~6.7k operations each). FINDING: at ~0.15-0.19 us an operation the bar cannot be
  met by cheaper operations alone; the operation count must fall. Both cases are passes run in full whose
  outcome an earlier pass already showed.
  DECISION (12-17): PASS TRANSITION REUSE. A pass of a loop body is a deterministic function of (a) the
  body (its operations and the evaluation's values: fixed within an evaluation), (b) each simulation's
  free list at the pass's start (best fit reads nothing else), and (c) the charged sizes of the outside
  instances the pass frees (those made before it: earlier passes, enclosing bodies). Live, pool and peak
  totals only offset the outcome. So the replay records each pass's transition -- entry free runs, the
  outside frees (each as its reference, range pass and the deeper loop frames at the free, so it is
  RE-RESOLVED in the new context by the replay's own reference semantics, never guessed by key
  arithmetic), the survivors (instances it made still live at its end, keyed relative to the pass), live
  change, peak excursion over entry live, new slots, exit free runs, nonzero count -- and a later pass of
  the same loop node and body whose entry free runs are equal and whose re-resolved outside frees name live
  instances of the same charged sizes applies the transition instead of running: the outcome is identical by
  construction (the same allocation decisions from the same free list and the same freed sizes), at the
  cost of its survivors and outside frees, not its operations. It nests: a pass applied inside an outer
  recording reports its outside frees to the outer recordings (re-classified there). It composes with the
  settle skip (the states it leaves are the states a run leaves). Disabled when the diagnostics record every
  allocation (record_). Precedent: memoised state transitions of a deterministic system keyed by the state
  that determines them -- Gosper's Hashlife (1984, "Exploiting regularities in large cellular spaces",
  Physica D 10) -- and the functional approach to interprocedural analysis, which reuses a procedure's
  summary wherever its entry state recurs (Sharir & Pnueli 1981; tabled resolution in logic programming).
  The allocator-replay literature (xMem arXiv:2510.21048; arXiv:2406.15776's allocator simulator) replays
  every event; none summarises repeated passes. Also, per operation: Instance::loops and made_in dropped
  (made_[d] holds only this run's instances by construction, audit 32), and the current passes kept with
  the frames instead of rebuilt each allocation.
  IN CODE (bdb28239, for round 13): Replay::run_pass applies a (loop node, body)'s last transition when it
  applies, else runs and records (begin_recording/finish_recording); "inside the pass" is an allocation
  serial (Instance::born >= the pass's first), exact where key arithmetic is not (a reference's absolute
  levels below its shared ones name other loops' passes, which a pass number cannot tell apart); outside
  frees carry their reference, range pass and deeper frames and are re-resolved with step/resolve over an
  explicit frame list; PoolSimulation::apply_transition sets the exit free runs (the capacity invariant
  kept) and checks the counts. walk_live is the one compacting walk of a loop's list (capture, the
  recording's survivors, compact). GET /plan replay_mean gains reused_passes. Proof by test: R3/R4 compare
  template answers to full traces, so a wrong transition shows as a discard; the diagnostics' record path
  runs without reuse, so a diagnosed mismatch compares against the plain replay.
  AUDIT 34 (bdb28239): no HIGH; determinism, born classification, survivor re-keying, nesting and apply's
  state proven. MEDIUM fixed (1497698d): a ranged free's loop count was taken as recorded -- a reference
  through outer frames' Rel levels can reach a head body's loop in one context and the middle body's
  (another node, another count) in the next, and a count that differs frees a different number of
  instances with every recorded key still live: every FreeRange execution is now recorded with its count
  (RangeCount) and re-read at the reusing pass's frames, mismatch = run. LOWs fixed: the duplicate check
  hashed; an outermost loop's head and tail passes (run once an evaluation) not recorded; apply's comment
  says the checks change nothing and a throw past them ends the evaluation as a run's would. Open (judged by
  round 13's numbers): the second list walk per recorded middle pass.
  ROUND 13 (build bdb28239; 8 SDXL 1/1, LTX a then b 1/1; 0 errors, 0 discards -- the reuse agreed with
  every R3 verification trace): SDXL denoise_base p50 3.31 ms (4.14), replay 2.71, operations 14,363
  (24,032), 35 passes reused an evaluation; hires p50 2.12; LTX text p50 8.08 (11.9), 33,848 operations,
  26 reused. FINDING: the LTX periods' free lists do not repeat until the settle point (pass 3 of 8):
  head 0, passes 1-3 and tail 7 run in full, ~6.7k operations each; reuse cannot shorten the allocator's
  own convergence. So the per-operation cost must fall too.
  AUDIT 35 (1497698d): no HIGH/MEDIUM; the range check proven to close the hole, the depth-0 exemption
  sound. LOW fixed (b479fd4d): a range count is recorded only for recordings a Rel level at or above their
  depth can vary it for (the bodies up to the recording's depth are fixed by its (node, body); inside the
  pass every body repeats). LOW answered: a skip inside a recorded pass notes nothing to the recordings,
  correctly -- skipped passes run nothing; their effect is the recorded state the transition reproduces.
  PER-OPERATION CUTS (in code, round 14): (1) an open pass's own allocations live in a per-depth slot table
  (Replay::locals_), freed by a reference whose every level is Same -- exactly the references to the open
  pass at their depth (make_ref: shared levels stay Same until the loops part or a Rel ends them) -- with no
  key built or hashed; the survivors move to live_, keyed, when the body ends (and to the loop's list,
  which no longer takes every allocation). This is the compiler's own split of locals from escaping values
  (stack allocation of non-escaping objects, Choi et al., "Escape analysis for Java", OOPSLA 1999),
  applied to the replay's instances. (2) site sizes once an evaluation (site_bytes_). (3) the program's
  replay indexes (body loops, allocations per body, local references) built once per variant by
  PlanVariant::index (generalising index_uses), not per evaluation. (4) eval_ms on the [plan] log line of
  a template answer, so the p99's evaluations can be read one by one.
  AUDIT 36 (b479fd4d..04c8db66): no HIGH/MEDIUM; the locals split, the range filter and the per-variant
  indexes proven. LOWs fixed (e2428893): eval_ms is every variant tried (the `answered` figure), never
  negative; an unindexed variant refused for every index; index()'s before-sharing contract said.
  ROUND 14 (build 04c8db66; 8 SDXL 1/1, LTX a, b 1/1; 0 errors, discards): SDXL denoise replay 1.77 ms
  (2.71) for the same 14,363 operations; p50 3.31, p99 7.12; hires p50 1.69, p99 1.82 (UNDER THE BAR). The
  eval_ms lines show the spread: 1.4-7.1 ms an SDXL answer, the phases outside the replay 1.3 ms of it --
  values_guards 0.56 (the WHOLE pool evaluated, every expression the trace ever made, and again for every
  variant tried before the one that applies, each failure writing its guard out as text), plans 0.45 (a
  walk over every operation of every body to count use executions), uses 0.32. LTX text: both jobs bound
  the same values (the encoder pads its tokens), so the second was a memo answer: no evaluation measured.
  CUTS (1ea7b884, for round 15): the evaluation reads only the nodes it needs -- the guards' and loop
  counts' closure first (a variant that does not apply stops there), then the rest (sites, uses, drafts,
  divisions) -- through ExprPool::closure and node-list evaluate/evaluate_atoms (the whole-pool forms
  removed); a failed guard is an index (failed_guard), its text written only where a message wants it
  (guard_text); use executions from per-body counts down the loops (body_times) and per-use body lists
  built by index(), not a walk of every operation. A template evaluation over 2 ms is logged at info.
  AUDIT 37 (1ea7b884): no HIGH/MEDIUM; every values read proven inside the two closures (atom-dependent
  nodes only in draft fields: atom_free), ascending ids a topological order (intern and restore enforce
  operands first), executions equal the old walk's. Fixed: the node-list evaluate says the caller checks
  the bindings and checks their count; no bounds check per node; no atom pass over the atom-free guards.
  Kept: the info line for an over-bar evaluation whatever the request (the tagger's evaluations are 0.1 ms;
  one over the bar is worth seeing).
  ROUND 15 (build 1ea7b884; 8 SDXL 1/1, LTX a, b 1/1; 0 errors, discards): SDXL denoise_base p50 2.65 ms
  (3.31), p99 8.47; values_guards 0.39 (0.56); hires p50 1.45 (UNDER). LTX text MEASURED: p50 4.14, p99 8.35
  (two evaluations, one a card), replay 5.05 for the same 33,848 operations. FINDING: the slow SDXL answers
  are all the 1024x1024 jobs (4.3-8.5 ms; every other size 2.1-2.2): the size most variants exist for, so
  likely several variants tried before the one that applies, each failing late (the uses phase: "operator
  chooses kernel"). The log line now names the answering variant's position (variant=i/n) to prove it.
  IN CODE (round 16): Gemma3's period repeat holds its sliding layers as a repeat of their own (d25a7432),
  so a sliding layer's pass is reusable as soon as the allocator repeats from one layer to the next, not
  only from one whole period to the next (LTX text ran 5 of 8 periods in full).
  AUDIT 38 (3de3da3b, d25a7432, f9cd05a0): no HIGH/MEDIUM; the layer order proven unchanged, nested
  same-name repeats harmless (repeats are ids; only "sampler_steps" is bound by name). Correction taken: the
  nesting helps the inner MIDDLE sliding passes only -- the inner head starts where the period does, and
  the full-attention layer is straight-line in the period body.
  ROUND 16 (build f9cd05a0; 8 SDXL 1/1, LTX a, b 1/1; 0 errors, discards): LTX text p50 2.12 ms (4.14), p99
  3.00, 19,003 operations (33,848), 46 passes reused. SDXL denoise_base p50 2.65, p99 6.15. FINDING (the
  variant=i/n field): the slow 1024x1024 answers were variant 1/1 -- not variants tried, but evaluations
  made while that key's R3 verification traces ran on other threads (each ~1 s of CPU and allocation; the
  log shows them interleaved), i.e. the learning phase's contention; the uncontended SDXL answers are
  2.1-2.8 ms. Still over the bar: replay ~1.7, values ~0.4, plans ~0.45, uses ~0.3.
  CUT (for round 17): a draft attaches each distinct prepared use once (alike uses share one; attach
  searches the plan's list, so attaching every use cost uses x distinct operators).
  PROFILE (round 16, the evaluation's own samples, preparation excluded): note_live 23% (every open window
  raised on every allocation: depth x allocations), the per-evaluation reach walk 7% (each loop entered
  walked its whole subtree for its frees' reach), allocation churn ~12% (a Transition and a Recording built
  and destroyed every recorded pass), page faults 5% (a fresh values vector of the whole pool each
  evaluation). CUTS (6a265ccf): a window raised innermost only, its pass raising the parent's when it ends
  (every window current when read: a pass reads its own at its end); loop reach per node built once by
  PlanVariant::index; recordings kept as a stack whose storage is reused and transitions overwritten in
  place (swapping buffers with the recording); one values buffer a thread (zeroed each evaluation).
  AUDIT 39 (c4c4710c, 6a265ccf): no HIGH/MEDIUM. Proven: every attach is idempotent so the dedup leaves the
  plan lists and order unchanged, alike uses differing in serves(k) still attach once per draft; the folded
  windows equal the old every-window maxima at every reader (capture, excursion, skip, apply; nothing reads
  a root window); loop_reach_ equals the old reach (a loop node lives at one depth); every Recording and
  Transition field is reset or swapped; nothing nests evaluate on a thread. LOW fixed (96a7be22, after
  round 17's compile: no behaviour change): one attached buffer an evaluation, index's loop walk .at()-checked,
  the values buffer's non-re-entrancy written at it.
  ROUND 17 (build 6a265ccf; 8 SDXL 1/1, LTX a, b 1/1; 0 errors, discards): SDXL hires p50 1.36, p99 1.37
  (UNDER); LTX text p50 1.69 (UNDER), p99 3.13; SDXL denoise_base (the steps-symbol variant, each job a new
  step count, so each a template+verify) 2.2-6.4 ms. The contention theory DISPROVED: the same set re-run
  against the warm store answered 7 jobs from the memo and evaluated one (a periodic check, nothing else
  running) at 4.71 ms for 896x1152 -- slower than the same size in the busy round (2.4-2.5). So the cost is
  the evaluation's own, larger cold (one job after idle: caches and clocks cold) than warm, i.e. what the
  evaluation touches. Note hires replays 13,995 operations in 0.73 ms, base 14,363 in 1.62: the same work
  at twice the time, so the base variant's replay does something hires' does not (more passes reused and
  skipped: 35/123 against 20/64 -- the apply and skip checks are the suspects). Profiling.
  VERIFIED (12-17): (a) 0 quarantines at every exit since round 4 (rounds 26, 27 too); (b) 0 template discards in rounds 5-27 (GET /plan discards {} for every op, round 27); (c) proven round 3; (d) the tagger sweep: round 27 GET /plan 7 "values" and 21 "range" traces (was 1,402 / 762); (e) moved to A4 (the 2 ms bar, one item).

#### B. Keys marked exact-only (each a lost template)

- [x] **B1** moss_pipeline.cpp:1995 "a MOSS init latent from a source picture". WRITTEN f130dbe1.
- [x] **B2** moss_pipeline.cpp:2398 "the MOSS decode's inpaint paste". WRITTEN 1ff5bdf7 + f130dbe1.
- [x] **B3** anima_pipeline.cpp:1104 "an Anima init latent from a source picture". WRITTEN f130dbe1.
- [x] **B4** anima_pipeline.cpp:1263 "Anima regional prompting". WRITTEN db5ff3b1 (with B6).
  ROOT CAUSE: build_region_masks took plain sizes and sliced each region's rectangle, the feather's radius
  was ceil(3 * 0.12 * min(h, w)) in doubles, and RegionalAttnState held plain grid numbers; the key carried
  the rectangles as reals. DESIGN: the masks are made at the latent's Dims; a rectangle is CONTENTS (row and
  column comparisons fill the same 1s the slice filled, so no allocation follows a rectangle), the radius is
  the exact integer formula min(ceildiv(9m, 25), m - 1) (proof in regional.cpp: 0.12f's error is < 1e-8 m and
  9m/25 is an integer or >= 0.04 from the next one, so equal for m < 5e6), the kernel arange(2r+1) - r;
  mask_for_seq_len/set_grid on Dims with the fallback's choices as guards. The key keeps only the structure
  (region count, prompt indices, per-region negatives, base present); the base ratio is contents (the branch
  runs whenever a base exists: base_ratio defaults to 0.2 when not > 0). The unused feather parameter is gone.
  Reference behaviour: hako-mikan sd-webui-regional-prompter attention mode (per-region cross-attention
  composited by masks), kept value for value.
- [x] **B5** anima_pipeline.cpp:1730 "the Anima decode's inpaint paste". WRITTEN 1ff5bdf7 + f130dbe1.
- [x] **B6** cosmos_dit.cpp:245 "Anima regional cross-attention". WRITTEN db5ff3b1 (see B4).
- [x] **B7** pipeline.cpp:2608 "SDXL full-res inpaint paste-back reads the request's size". WRITTEN 09912ff0.
  ROOT CAUSE (B1-B3, B5, B7, one cause): every CPU-prepared picture (source, crop, masks) entered a trace
  through transfer_prepared_tensor, i.e. `.to(meta)` with plain sizes, and the paste box was plain integers,
  so nothing followed the symbols. The pictures are all at the stage's canvas (anima_image.cpp transform and
  prepare_inpaint resize them to it), so their sizes ARE formulas of the latent symbols; only the box (it
  follows the mask's content) and an own-size picture (an enhance source, a reference) are new sizes.
  DESIGN: fb::prepared_input(host, device, Shape) (on Meta meta_input at the declared Dims, on a card the
  declared sizes are checked and transfer_prepared_tensor runs); InpaintBox {x1, y1, height, width} as Dims;
  the full-res paste-back had THREE copies (SDXL apply_overlay port, MOSS, Anima: duplication found and
  removed) and is now paste_inpaint_box + blend_inpaint_overlay in inpaint_common; mask_feather and
  masking_fill are on Dims (their size decisions: the downsample loop, the radius clip and the pyramid's depth
  are guards; the radius clip pins only the rare picture narrower than the kernel). The families declare the
  box (and an own-size picture) as symbols: ImageSizeLayout and add_picture_sizes/read_picture_sizes shared by
  MOSS and Anima, key_prepared_inpaint for SDXL; the prepared image is keyed by structure and layouts when
  templated. Newly templated ops: MOSS/Anima init latent with a picture, inpaint encode, enhance encode and
  source, MOSS reference encodes, MOSS/Anima/SDXL decodes with the only-masked paste. SDXL: its sizes are
  multiples of 8, so the decoded canvas is the request's and the old scale-and-clamp of the box was the
  identity (the box lies inside the canvas by crop_region/expand_region): removed.
  Prior art (research): Forge/A1111 apply_overlay (processing.py) is the reference behaviour, kept bit for
  bit (same interpolation, clamps and blend order). No published memory planner treats crop-and-paste boxes
  symbolically; PyTorch's dynamic shapes would mark the box sizes dynamic and guard on them, which is what the
  symbols and the slice rule's guards do here.
- [x] **B17** (found 12-17) MOSS DiT with reference pictures (image_family_resource_plan.cpp moss_template:
  `!request.ref_images.empty()` returns no template): each reference latent's sizes as symbols (§7: RH, RW per
  reference); the reference encodes are templated by f130dbe1. WRITTEN 1be09b28.
  FOUND WHILE WRITING: (a) the MOSS inpaint denoise was exact-tier too (the template took only two inputs);
  (b) the reference pass's work is once a stage while the replay's forwards scale to the run, and the split
  was a pair of numbers measured around prepare_references on the exact tier only, which a template could not
  evaluate. DESIGN: one general mechanism, plan::OnceWorkScope (plan_operator.hpp): operator uses made inside
  it are once-a-stage work. StageResourcePlan::once_compute_operations / once_operator_invocations carry that
  part everywhere the totals go: OperatorUseScope counts it, plan_repeat's skipped passes extrapolate it,
  OperatorUse::once records it, ProgramUse::once marks the template's use site (a pass whose use differs in
  once-ness from its body's refuses the template), evaluation sums executions x prepared work into it, R4
  compares it, the plan store keeps it (format 4), merged text plans sum it. All compute is operator uses
  (OperatorUseScope is the only adder; checked), so the split is exact. scale_denoise_plans scales only the
  forwards' part, one path for exact traces and templates (the exact-only branch and Impl::reference_*
  removed). moss_template's denoise: the packed text, the latent, an inpaint's clean latent and keep mask at
  the canvas ([1,128,h,w], [1,1,h,w]: stage_inpaint_encode), each reference latent [1,C,RH_r,RW_r] at its own
  symbols moss.reference.r.h/w (C keyed); the planner's shape check against the real inputs still guards it
  (a mismatch logs and plans exactly). The reference pass is Dim-traced already (fb::dim, cache.tokens,
  moss_reference_rope_tables over Dims; moss_dit.cpp is an S1-checked source).
- [x] **B8** sdxl_resource_plan.cpp:289 "a non-contiguous SDXL VAE source". WRITTEN cd548994 + b2882fd2.
- [x] **B9** h3_resource_plan.cpp:149 "a non-contiguous H3 input". WRITTEN cd548994 + b2882fd2.
  RESEARCH (Sources 25): torch.compile meets the same problem for its inputs. ShapeEnv._compute_symbolic_stride
  (torch/fx/experimental/symbolic_shapes.py, main) visits the strides from the smallest and matches each
  against the candidates size x stride of the dimensions already placed; a match becomes that expression, any
  other stride a fresh symbol (0 and 1 stay constants). Tensor::to with preserve_format keeps a dense,
  non-overlapping layout's strides and makes any other contiguous (PyTorch's memory-format semantics), and our
  tensor_transfer makes every cross-card input contiguous (tensor_transfer.cpp).
  DESIGN, one rule for every family (fb::input_layout, plan_access.cpp; final form 14cd9d02 after its audit):
  - The layout is the one the input ARRIVES in on the card planned for: an input on another card is row-major
    (tensor_transfer), a non-dense host input is row-major (transfer_prepared_tensor), else its own.
  - Exactly row-major (size-1 dimensions included, as fb::empty makes them): `contiguous`, one key flag.
  - Otherwise the dimensions above size 1 form a chain from the largest stride to the smallest. Each stride is
    `next` (the inner chain dimension's size x stride: a permutation of row-major, channels-last, a transposed
    producer), else `multiple` (a whole constant multiple of the inner stride: a channel slice of a larger
    producer; the producer's extent is the constant, the sizes stay symbols), else a `constant` (the innermost
    stride, a broadcast 0, a crop of a larger picture's rows). A size-1 dimension's stride is `same` as or
    `outer` of a chain dimension's (the innermost match), else a constant: the candidate map of PyTorch's rule.
  - PyTorch's fresh symbol becomes a key constant (or a constant multiple) here: such a stride is the
    producer's structure, not the job's size, and a key constant needs no guard.
  - PlanRequest::tensor/key_layout key the chain and each stride's kind and number; fb::meta_input rebuilds the
    strides as formulas of the symbols (empty_strided; fb::empty when row-major) and checks them against the
    job's tensor at the trace's values.
  Removed by this: PlanRequest::strided_tensor (every stride keyed), LTX's three "a strided input: the exact
  tier" paths (connect, DiT context and guide, VAE decode), the image family's contiguity gate on templated
  inputs. AUDIT (Sonnet, cd548994/b2882fd2): 2 MEDIUM, 3 LOW, 1 NIT, all fixed in 14cd9d02: (M) a non-local
  strided SDXL decode latent was traced strided but arrives contiguous (now the arrival rule); (M) the image
  family's templated inputs and (L) LTX's prompt masks were rebuilt in their layout without keying it (now
  key_layout); (L) size-1 ties and slices over-keyed (now the chain without size-1 dimensions, and
  `multiple`); (L) a size-0 dense chain could fail the rebuild check (now empty_strided with the exact
  strides; row-major uses max(size, 1) as at::empty does); (NIT) stale comments. Verified at the build by an
  H3 and an SDXL hires job (their templates stay templated: no "exact_only" line).
- [x] **B10** h3_resource_plan.cpp:679 "H3 attention profile or window simulation". DECIDED (12-17): stays
  on the exact tier, by design. RESEARCH: both are developer diagnostics (h3_attn_profile.hpp: the profile
  samples 64 query rows of one block to report attention mass; the window simulation "exists to answer 'does
  this wreck the video?', not to be fast"), switched by [minimax_h3] attn_profile / attn_window, off on every
  burrow (read 12-17: glucose conf/foxburrow.ini, sucrose, maltose). Each diagnostic run sets its own knobs
  (report block, window), so its key is new every time and a template would never be read again: the exact
  tier is the designed home of a one-off key (§5.4). Kept: the key carries both switches, so a diagnostic
  never shares a production key.
- [x] **B11** h3_resource_plan.cpp:687 "H3 VDN attention". WRITTEN c7031f52; audited 12-17 (no defect; LOW/NIT fixed in 4ed7c296). P1's H3 step is done (every family is on
  plan_stage, P1 status), so templating VDN is owed here. VDN is a trained replacement attention (vdn_dir
  weights), configured off everywhere today, but it is a model feature that may serve production (E1).
  DESIGN: H3VdnCtx's geometry (text_len, video_start, F, L, grid_h, grid_w) becomes plan::Dim (constants in a
  real run); h3_vdn.cpp's window loop over F is a loop whose count is a guard (one template per F, the
  frame count's own structure: per-frame windows are separate kernels); the VDN kernels' Meta branches
  (h3_vdn_kernels.cu, E1) take their sizes from their tensors through fb:: (the .cu is not S1-parsed: kept
  by review, §S1 note in CMakeLists).
- [x] **B12** h3_resource_plan.cpp:709 "H3 Veda sparse attention". WRITTEN 693c94dd; audited 12-17 (1 MEDIUM, 3 LOW, 3 NIT: all fixed in 046551d5). Veda is ON in production-shaped
  config on glucose (conf/foxburrow.ini: veda_models = minimax_h3_fl2va_pruned_w4a8_mixed_veda).
  RESEARCH (h3_veda.cpp read in full 12-17): the "data-dependent kernels" note is wrong for allocations. No
  allocation depends on tensor contents: every shape is a deterministic function of the geometry and the
  bundle: the tile plan (VedaBundle::select: nearest log aspect ratio, rounded to 1e-3, then frames, then
  padding), the references' least-padding tile shapes, the layout's tile counts (video, reference, global),
  the padding slots P = n_tiles*128 - seq_len, the flags "some tile has padding" / "some tile is empty", and
  per block of the selection the list width k_hi = split_budget(budget.per_row(real_tokens, n_cols)) (a
  double budget: value * ceil(tokens/128)^2 / n_cols, floored). The decisions made in floating point are the
  plan choice and k_hi (Q-E: "rewrite in integer arithmetic, or the exact tier").
  DESIGN (better than both Q-E options): DERIVED SYMBOLS. The planner computes Veda's numbers per job in
  plain code, with the SAME functions the run uses (no second implementation, no change to the reference's
  float behaviour), and declares each as a size symbol, as the inpaint box is (B7): the plan's name, the tile
  shapes and the two flags are key fields (structure); per tile shape n_video, n_ref, n_global and, per
  selection block, the list width are symbols. In the trace the Veda context carries those Dims, the layout
  is made on Meta at them (fb::empty), and the planning twins (pool, logits, select, attention; and
  sage_attn_fp8_veda's Meta branch) take Dims. The head chunk loop (chunk_bytes / (slots * dim * bytes)) is
  a floordiv of a constant by a formula and its count a guard. A rewrite into integers was rejected: Veda
  is a port of a reference (selection.py, plans.py) whose choices the trained predictor expects; changing
  them changes images. Prior art: PyTorch's unbacked/backed SymInts for data-derived sizes
  (torch._dynamo "mark_dynamic" and size-oblivious guards) treat a size computed outside the graph as an
  input symbol: the same idea.
  B11 FOUND: the planner built VDN's geometry from the request's plain MinimaxH3Geom (grid.lat_t, lat_h),
  the run from the pack; one h3_vdn_context now serves both (duplication removed). fb::as_strided and
  fb::storage_offset added (the overlapping chunk windows); h3_vdn.cpp, inpaint_common.cpp, regional.cpp,
  h3_veda_plan.cpp joined the S1 check (each now on a templated trace).
  AUDIT FIXES (046551d5, 4ed7c296):
  - veda_select allocated by its own width count while the planner declared veda_block_width: the one width
    rule is now shared (veda_kept_tiles, veda_block_split), so symbol and tensor cannot drift.
  - **topk's hidden scratch (new, every family):** torch::topk on CUDA allocates, through the caching
    allocator, a dense copy of a strided input and, when `should_use_multiblock(slices, slice)`, mbtopk's seven
    buffers (kthValues, ks_to_find, desired, counts [blocks x 256 shorts], digit_cum_sum [slices x 256 u32],
    withinKCounts, kthCounts); blocks = slices x ceil(slice / (items x 256)), items =
    clamp(ceil(slice x slices / (SMs x blocks-per-SM x 256)), 4, 64), blocks-per-SM = min(regs-per-SM /
    (40 x 256), max-blocks-per-SM). sbtopk allocates nothing; a sorted result sorts in place while k <= 4096
    (should_use_small_sort), above it goes through cub's full sort. Source: PyTorch v2.13.0
    aten/src/ATen/native/cuda/TensorTopK.cu (lines 1268-1390, 1475-1560), TensorTopK.cpp (topk_out_cuda), Sort.h,
    Sort.cpp, SortStable.cu, read 12-17. (General literature: radix top-k on GPUs, RadiK arXiv 2501.14336.)
    DESIGN: fb::topk (k a Dim) + an aten::topk shape rule + a "topk" operator use whose preparer replays that
    logic from the evaluated geometry and the card's properties (a library workspace, §5.3: exact per
    evaluation, not a formula). A sorted k above 4096 is refused loudly (cub's temp storage is not modelled;
    no Veda geometry reaches it: k <= the video tile count). Veda's run and its twin both call fb::topk.
  - The select twin now declares every temporary the run makes (row numbers, the empty-tile mask, own/col and
    their operands, bresenham's upload, positions); veda.<shape>.slack keyed (an empty pad_slots is no
    allocation, so it is structure); veda_numbers memoised per predictor file version + geometry.
  - **Sage buffer duplication (VDN audit):** sage_attn_impl, the VDN window and Veda each had a planning copy
    and a run copy of the same quantised-operand allocations (six lists). Now one list on Dims
    (sage_qk_buffers, sage_v_target, sage_v_buffers) that both paths call; VDN and Veda are one body each.
  - A disabled VDN context carries no rows; the dense-attention warning distinguishes a DiT without branch
    weights from a clip under h3_vdn_min_frames.
- [x] **B13** ltx_resource_plan.cpp:146 and ltx_dit.cpp:1752 "LTX CUDA graph: the capture layout is the job's sizes".
  WRITTEN 59ce5408 (+ one-declaration follow-up). ROOT CAUSE: the graph alternative's retained component was
  named from the trace's plain capture layout (graph_geometry_signature_ read on Meta), so any key offering
  the graph was exact-tier. The graph's MEMORY is already a template quantity (its storage is the trace's
  workspace-reuse bytes); only its IDENTITY is per geometry. DESIGN: the planner's `finish` (per job, plain
  numbers) names the captured graph from a digest of what fixes the capture (latent sizes, audio latents,
  fps, dtype, context dtype and sizes, guide, audio); the run receives that key through begin_graph_stage
  and publishes the residency under it (one identity for planner and residency; the run no longer
  recomputes one). The Meta forward runs eager and reads no plain size. Prior art: PyTorch CUDAGraph Trees
  re-record one graph per distinct input shape while sharing memory accounting
  (docs.pytorch.org/docs/2.13/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html): identity per
  shape, memory model shared, as here.
  AUDIT (12-17) + FIXES 951335d1: the planner's key was finer than the run's capture check (two jobs of one
  token count and different aspect shared a capture published under the first job's key, so the second's plan
  pinned nothing resident). Now the plan's component IS the run's capture identity (forward_av_graphed clears
  a capture made under another; the run's own layout digest is gone); the Sage switch joins the digest (it
  changes the captured kernels). topk: mbtopk's two CUB InclusiveSumByKey temp blocks are planned (asked of
  CUB on the card: topk_scan_storage_bytes; LibTorch bundles CUDA 13.2's CCCL, the engine builds with 13.3's
  CUB 3.3.4: a scan's tile state, rounded to the allocator's 512-byte blocks), the launch count is read from
  TensorTopK.cu (copy; fill, two memsets, three kernels per 8-bit radix pass of sizeof(T), the k-th counts,
  two two-kernel scans, the gather; sbtopk one; the in-place sort one); fb::topk refuses a sorted k above 4096
  on a run and in a plan (a guard), so the unplanned full-sort path (SortStable.cu's three cub branches) is
  never evaluated; S1 refuses raw topk in checked sources (the Gemma MoE router converted; Gemma's sampling and
  the tagger, real tensors only, keep torch::topk: a sampling top-k may exceed 4096). The V head-dim source
  in the shared Sage buffers is V's own: sage_resource_plan refuses value_width != query_width, so it is Q's.
  AUDIT (12-17, 673b6ed3 + f2476a51 + 951335d1 + 1a050c73): B14/B15, the LTX alias and the graph identity
  verified correct (Math tiles, InPlace, needs_grad, use-nested repeat, arange stash vs rule, choice compare;
  mbtopk's 9 + 3 sizeof(T) launches and seven buffers against TensorTopK.cu). FIXED:
  - MEDIUM: C2's final form was vacuous: fb::meta_input's own allocation reads every input symbol, so only an
    input built at plain sizes was caught, not plain sizes read past it. Now meta_input notes its storage
    (PlanTrace::note_input, TraceAllocation::input, ProgramSite::input) and read_symbols leaves it out; an
    empty input (numel 0, every allocation 0 bytes) declares no input symbol.
  - LOW: CUB's scan size came from the engine's CCCL (CUDA 13.3, CUB 3.3.4), LibTorch's kernels from CUDA
    13.2's (3.2): CUB tunes tiles per release. The query moved to src/torch_cub_sizes.cu, compiled with the
    toolkit LibTorch names (build-version +cuXYZ -> /usr/local/cuda-X.Y/include/cccl first, that file alone;
    CMake refuses a missing toolkit). prepare_use caches the answer per geometry and card.
    FLEET (read 12-17): LibTorch is 2.13.0+cu132 on every burrow; CUDA 13.2's CCCL is on glucose and
    carbohydrate only (sucrose 13.3; maltose and the LLM VM 13.4). The header-only package cuda-cccl-13-2
    (13.2.86, NVIDIA's CUDA repo, the one glucose's headers come from) must be installed on sucrose, maltose
    and the LLM VM before their next build: a host change, the OWNER's (told 12-17).
  - LOW: forward_av_graphed cleared a capture only for a valid plan component; now also with none, and when
    the live Sage switch differs from the capture's (a reload between plan and run): the capture always
    matches the forward that replays it, and a row published under a reloaded key self-heals on next use.
  - LOW: the in-place sort launches nothing for k = 1 (Sort.cu returns at once): counted only for k > 1.
  - NIT: S1's ::torch::topk never matches (torch reaches at:: by a using-directive): one name. The query
    guards future checked sources; plan_access.cpp, gemma4_model.cpp and h3_veda.cpp are not checked sources
    (their remaining plain reads are planner code), so it flags nothing today.
  - NIT: stale check_templatable mentions marked superseded.
  AUDIT 2 (12-17, 1be09b28 + ab56729a; no critical/high): once-work traced correct on every path (once <=
  total proven: exact, repeat extrapolation, template evaluation; store, R4, finish), MOSS inputs' order and
  shapes match the decomposer (stage_decomposers.cpp), the key separates every reference-pass dependency,
  CUB's versioned inline namespaces keep 3.2 and 3.3 apart. FIXED (next commit): CMake reads CUB_VERSION from
  LibTorch's toolkit and torch_cub_sizes.cu static_asserts it found that CUB (an include-order change can no
  longer pass silently); scale_denoise_plans throws if once exceeds the whole; a funded LTX graph with no plan
  component throws instead of recapturing each forward; text_embed_plan's per-shape multiplication scales the
  once fields; the committed-plan log shows once_operators; a comment wrapped. ACCEPTED, with reasons: C2
  refuses an input whose sizes reach the plan only through its own storage (slower, never wrong; the
  milestone tests read every reason); an empty input declares no input symbol (all its allocations are 0
  bytes); the +cuXYZ regex is PyTorch's tag form (one-digit minor, cu118..cu132) and a source-built LibTorch
  without it is not a fleet build.
  Kept: items > INT_MAX throws in the preparer at a real job's geometry only (evaluation runs at real
  bindings), where LibTorch refuses the launch too.
- [x] **B14** attention_plan.cpp:584 "the math attention backend is planned with plain sizes". WRITTEN 673b6ed3.
  The backend is already the prepared operator's choice per evaluated geometry (its `choice` is compared at
  evaluation, so a binding where Flash or Efficient is chosen is not served by a Math variant); only the
  Meta execution read plain sizes. DESIGN: the query-tile loop is fb::plan_chunks over d.query_tokens with the
  tile `min(stage query tile, query tokens)` as a formula (AttentionPlan keeps the requested tile beside the
  prepared one); InPlace passes (each writes only into the output made before the loop: §5.2a lets an exact
  plan count the settled middle passes), Kept when autograd records the softmax; the causal rows through a
  new fb::arange(start, end) (both bounds stashed by position for the arange rule).
- [x] **B15** attention_plan.cpp:586 "empty attention is planned with plain sizes". WRITTEN 673b6ed3: the zeros
  at Dims (a zero token count is a key constant by S3, so the backend choice itself is structure).
  check_templatable (both exact-tier fallbacks) removed, from the managed path and simulated_attention.
- [x] **B16** (found 12-17) ltx_resource_plan.cpp ltx_image_encode ("the guide encode: one picture, exact").
  WRITTEN f2476a51. ltx_encode_guide and the encoder (ltx_vae.cpp, S1-checked) were already on Dims; the
  planner now traces at the picture's symbols (fb::meta_input; [1,1,3,H,W]: batch, frame, channels
  structure) and sets templated. (It was exact-tier before, not unsound: the LTX planner defaults
  templated=false.)
  FOUND: the LTX DiT declared a single-stage job's base latent (blh, blw) as symbols of their own, equal to
  lh, lw; the base pass reads blh, so lh/lw went unread. Now aliased (one symbol each); caught by C2 below.

#### C. The compiler accepts a wrong template silently

- [x] **C1** An allocation that follows the picture can be recorded as a constant (the SDXL VAE upsample's
  scale-factor output, fixed in 8d38d78b) and is caught only by R4 at the next size. FORWARD FIX: the trace
  knows when an operator whose inputs carry symbolic sizes produces an output with no symbolic size; that
  is an unexplained shape, refused at trace time, so no such template is ever stored. RESEARCH.
  RESEARCH DONE: the hole is not in the trace but in S1's reach. "An operator given plain integers" (S2) is
  sound only if every integer passed through an S1-checked read; LibTorch's C++ frontend reads sizes in its
  own inline header code (outside the main file S1 checks) and passes computed integers. Every frontend
  function the engine calls was read in LibTorch 2.13's headers: pad, conv2d, avg_pool2d, grid_sample pass
  arguments through; interpolate computes output sizes (_interp_output_size). The forward fix is not a
  heuristic at trace time (a constant output from symbolic inputs is legitimate: adaptive pools to 1x1,
  empty with constant sizes) but closing the hole at its source: WRITTEN 0ea8fabb: fb::interpolate covers
  every mode (same operators and arguments as the frontend with a size; area's Meta stand-in moved into it),
  all 29 frontend calls converted, rules for bicubic and the antialiased variants, and the S1 query refuses
  any other torch::nn::functional call and any stock frontend module forward except containers, SiLU,
  Dropout, Identity. Verified by the S1 check over the checked sources in the next build.
  VERIFIED (12-17): the S1 check is the plan_size_check target in ALL (CMakeLists.txt), run per checked source on every build; builds 19-28 pass it (33 sources stamped).

- [x] **C2** (found 12-17, B16) An input whose declared sizes the trace never reads was built at plain sizes
  (fb::meta_like where fb::meta_input was meant): the template is one job's sizes served to every job of its
  key, and nothing refused it. FIRST FORM (f2476a51) refused any unread symbol in PlanVariant::compile; WRONG,
  withdrawn the same day: the image templates (moss_template, anima_template) declare every family size for
  every op on purpose, so an op that never reads a size shares one template across its values (sound: its
  plans do not depend on it). FINAL FORM: PlanRequest records the symbols tensor() declares (an input's
  sizes: input_symbols); after compiling, template_trace asks the variant which symbols anything it consumes
  reads (PlanVariant::read_symbols: allocation sizes, repeat counts, use geometries, plan fields, kept guards)
  and refuses the template when an input's size is unread (the key served by exact traces, the reason naming
  the size). The milestone tests read every such reason.

- [x] **C3** (CLOSED 12-19 20:15: T1 in plan_rules_check, T2 and T3 on glucose 12-18 14:46-14:59 passed; 0 rrdb discards in every P3 reading since, 13,177 stage runs on 12-19 among them. T4 was a before/after cost comparison against the 12-18 build, which can no longer be run; the P3 readings since show no cost regression. Found 12-18 08:21 on glucose, P3 window; WRITTEN 12-18, then built) **A decision LibTorch
  takes before dispatch recorded no guard.** The upscale `rrdb` template was discarded at 1632x1280: the
  tiled forward cropped a padded canvas with `narrow(...).contiguous().to(...)`, the crop is the whole
  canvas exactly when the tile divides both sides, and `Tensor::contiguous()` then returns the tensor
  itself without dispatching, so a variant traced where six alternatives alias was served where four of
  them copy (48HW by aten::empty_strided against 24HW by aten::empty). R3 did not separate the sizes: its
  division entry for ceildiv(W, d) asked whether W is 1 more than a multiple. Confirmed on build 1ef234eb
  by a two-job run (to-do plan 2.2c T0, 10:13: the predicted first difference on both cards). FIX: rule S9
  (ec267acc), the upscaler's forward written without the crop (da4da1ec: cores clipped into an
  output-sized canvas in the caller's format, one program at every size), R3's second division fact and
  hashed guard placement (7e7bfbcd), tests in plan_rules_check (the port against LibTorch's flags over
  every small layout; the whole-or-strided crop refused both ways). Full reading, research and
  alternatives: the to-do plan, "DESIGN 2.2". Closes when the build's T1-T4 pass and the P3 window shows no
  discard. The two older open discards (12-16 testset 2 (e), SDXL VAE decode tile=0 at 1024x680, and
  testset 3 (c), the H3 VAE decode's 7 MiB bmm) are CLOSED by the same reading: fixed by 8d38d78b / 0ea8fabb
  and by A1, with passing periodic checks on build 1ef234eb (07:03:24 both cards; no "no output's storage"
  line since 06:50).

#### D. Items earlier audits "accepted" (each is a defect to fix)

- [x] **D1** Gpu::claim_tag_stage (gpu.cpp) still plans on the scheduler thread outside PlanNoTraceScope; tag
  stages are placed outside the plan workers. First attempt (worker-built tag plans, 932d9551) reverted on
  the owner's question "Do we even need to plan a tagger stage?? The tagger is excluded from the scheduler
  normally, it just exists always loaded on cards that use it." Finding: no. The seat is sized over every
  token grid; every grid runs the same operators at the same geometries (NaFlex pads the sequence to its
  whole length; only the position embedding's resize differs), so one plan (the largest grid's, each byte
  field raised to its maximum over all grids) serves every picture. WRITTEN e67a9f09: the seat keeps that
  plan per card, claim_tag_stage commits it (no planning, nothing traced, the undersized warning gone by
  construction), the seat's first forward runs under it, tagger_resource_plan and TagStage's picture size
  removed. Verified by a tag job after the build.
  VERIFIED (12-17, round 29, build 29): the tag job passed (seat committed at boot: "seated in 554 ms: 1524 MiB
  held for good"). Round 28's tag failure was the test line (width/height, which a tag request no longer
  takes since this item): fb_release_utilities.jsonl's line corrected to _input_width/_input_height (79e9c044).
- [x] **D2** A card the workers passed over (another job's reservation) offers no plans, so "won't fit" and the
  reroute wait until it frees. Finding: ask filtered on accepts_job_family, a momentary condition. The capture
  gate is process-wide (vmm_space.hpp:475), so a build on a busy card is no new kind of interference.
  WRITTEN 4fbd04d2: ask covers every card the stage may run on (online, not defragmenting, not OOM-marked,
  lane config, pin). It excludes a card designated for another job's training unless the job is already
  reserved there. Verified after the build: no "not plannable yet" on reserved cards.
  VERIFIED (12-17): rounds 19-28 logs: 0 "not plannable yet" lines.
- [x] **D3** ask and placement can disagree about a card within one tick: one extra pass. Removed by D2 (the ask
  no longer reads the reservations that change within the tick). WRITTEN 4fbd04d2.
  AUDIT of 4fbd04d2 (2 MEDIUM, 4 LOW) fixed in 2788d8d9: refusing cards' builds are BACKGROUND builds. The
  gate waits only for accepting cards. Background throws never give a card up and are re-asked when the
  card accepts. Builds are queued behind the ordinary ones and held while a training segment captures.
  rebuild_plan and composite builds respect refusal.
  VERIFIED (12-17): with D2 (no extra pass logged).
- [x] **D4** Composite give-up warning repeats once per job end; a key that moves faster than its build gets about
  one build per job end. WRITTEN 17968b54: said once per key until read (repeats at debug). The one build
  per job end is the designed retry (the work changes). The key moving faster than its build is request
  values outside the template, removed by P1's typed PlanKey (noted there).
  VERIFIED (12-17): rounds 19-28: no repeated give-up warning; the key moving faster than its build removed by P1h (cohort members as symbols).
- [x] ~~**D5** Books and the memo keep operator plans across a card reset.~~ Not a defect, proven: the plans
  hold context-bound state (ConvolutionPlan's per-thread cuDNN executables and its Arena&; nvfp4's
  cublasLtMatmulAlgo_t is plain data), but no context reset happens in-process. GpuRecovery
  (gpu_recovery.hpp:11-12) exits the process (status 75) for the supervisor to restart on any primary-context
  reset, and Gpu::go_online refuses an abandoned or poisoned arena (gpu.cpp:3115). A card comes back Online
  in-process only on the same context and the same arena, where every plan is still valid.
- [x] ~~**D6** The templated tier under the scope answers only from the memo or a book, so a new size waits for a
  worker build.~~ Not a defect, proven: a variant's evaluation prepares operators for new geometries (cuDNN
  and attention plans, plan_cache.cpp:833-836), which can be slow and may need verification, so it belongs
  off the tick. It costs no latency: start_plan_builds gives the builds it queued kPlanReplayGrace (20 ms),
  so a fast evaluation is placed in the same pass, and a slow one would otherwise stall placement for every
  card.
- [x] **D7** The upscaler offers tile alternatives halved down to 1 px. Research: no published floor (chaiNNer
  pre-estimates a tile from VRAM since v0.14.0; auto_split implementations recurse into quadrants with a
  32 px overlap). From the model: a tile t with halo p computes (t+2p)^2 for t^2; below t = p the memory
  saved by all further halvings is at most (3/2)^2 while work grows from 9x without bound. WRITTEN 7d1af8f3:
  halvings stop at tile_pad (1 px when the pad is 0). Behaviour: a card on which only a tile smaller than
  the halo would fit no longer takes that upscale (told to the owner).
  VERIFIED (12-17): round 26 planned the upscaler (family=upscale op=rrdb, 4 plans) with halvings stopping at tile_pad; 0 errors.
  (Since E6 the ladder is tile_ladder's fixed rungs, stopping at the first rung at or above tile_pad.)
- [x] **D8** The tagger seat sweep costs about 2 s per seat sizing. Finding: the cost was on the scheduler
  thread: each load retry of an empty-held seat swept again only to notice a changed file by size, and a
  stale seat was sized in seat_tagger on that thread. WRITTEN 11780f63: the retry compares the source's
  digest (tagger_seat_sized_for), and runtime sizing runs on the tagger lane's thread
  (Gpu::note_tagger_size, then the woken pass claims); startup sizes all cards side by side (next commit).
  The sweep itself stays exhaustive (every grid: the 10-08 glucose finding that the maximum is not at the
  extremes). Verified after the build: seat sizing lines and no scheduler stall.
  VERIFIED (12-17, build 28 boot): "[tagger] seat cuda=0 jtp3_hydra: 5044 grids sized in 253 ms" (was about 2 s), on the lane thread.

#### E. Unrelated issues found during this work (fixed in the same pass)

- [x] **E1** H3 VDN planning bug (recorded earlier as out of scope). Cause: h3_vdn_kernels.cu's wrappers
  launch on any tensor and tconv_act2 requires CUDA. WRITTEN (see git log, "VDN kernels plan on Meta"): each
  wrapper makes the same tensors on Meta and returns before the launch. Templating VDN (B11) belongs to P1's
  H3 step: its window loop's count follows F, a structure guard of the H3 key once H3's sizes are Dims.
  Verified after the build by an H3 job with the VDN switch on, on glucose's test config only.
  FIRST RUN (12-17, rounds 28-29: vdn = true, veda_models off, glucose test config, restored after): the H3
  DiT plan with VDN had never run. Found in order, each FIXED: (1) the out-projection's FP8 scale used the
  full max(), no Meta kernel in LibTorch 2.13: amax() (79e9c044, same value); (2) the text state's
  cholesky_inverse, no Meta kernel: a stand-in allocating what CUDA's MAGMA path does, the result and a
  working clone freed on return (PyTorch BatchLinearAlgebra.cpp cholesky_inverse_out_info; cuda/linalg
  apply_cholesky_inverse) (b05794eb); (3) a probe (every op the VDN code calls, run on Meta outside the
  engine) and the rule table: cumsum, softplus, amax, linalg_vector_norm, eye, baddbmm (out=),
  linalg_cholesky_ex had no plan rule (the key would have been served by exact traces): ruled, each with a
  plan_rules_check case (c888cd4c). The probe also showed flip and abs lack stock Meta kernels: the engine
  registers both (meta_operator_plan.cpp). Audit 50 LOWs fixed (3d7e10a6: the unused h3_vdn_resident_bytes
  removed; the load line not logged for the Meta replay). Round 30 reruns the VDN job.
  (4) _scaled_mm (the FP8 out-projection, fp8_scaled_linear) has no Meta kernel, and fp8_scaled_linear read
  its sizes raw: ONE fp8 GEMM, fp8::scaled_gemm (Meta-aware), now serves LinearImpl's promoted and recorded
  paths and fp8_scaled_linear (three _scaled_mm copies, one of them without the Meta branch), sizes through
  Dims, the per-row quantiser wrapper removed (3758e320, 5b246543; audits 51-52 fixed: kFp8FastAccum moved
  to fp8_native.hpp, the stand-in column-major as LibTorch restrides it, checker cases added).
  ROUND 30 (build 30, plan_rules_check PASSED 0 failures): the H3 VDN job and an Anima job (LinearImpl's fp8
  path) PASSED 2/2. One defect: the H3 VDN key discarded "aten::addmm_ has no shape rule" (the default
  LoRA's in-place add): ruled with a checker case (0719a431). Round 31 reruns the VDN job for the template.
  ROUND 31 (build 31, plan_rules_check PASSED 0 failures): the H3 VDN job PASSED 1/1, 0 [error] lines, the
  h3_dit_sample key traced with no discard and no unruled operator. E1 CLOSED (audit 53: no finding above LOW;
  its nits fixed in 7b200fa6).
- [x] **E2** Maltose cuMemAlloc OOM (recorded earlier as out of scope). Found on the LLM VM (maltose's GPU VM):
  346 refusals on the LLM card's stock allocator, each with the bytes free in the cache, followed by
  torch's empty-cache retry (a card sync). Callers: gemma4 attention_global's per-step prompt keys (up to
  128 MiB, exactly 65,536 keys x 2,048 B) and int4_experts_grouped's pairs (190-245 MiB), both sized per
  step: fragmentation. (expandable_segments is refused on this workload: main.cpp:950.) WRITTEN 93c41481
  (per-lane prompt-key scratch) and ec004ab0 (per-lane ExpertScratch). Also found: a chunk reads up to
  kMaxSoftTokens - 1 past step_tokens (an image is never cut), so the probe under-measured the working set.
  Engine::max_step_tokens now bounds the probe and the scratch, and image_rows enforces the image bound.
  Verified after the build on the LLM VM's log (no cuMemAlloc refusals); the LLM VM restart is the
  owner's order.
  AUDIT (ec004ab0, 93c41481, 61325161, 2788d8d9): fixed in f6d3409c.
  - CRITICAL: Lane declared `experts` twice; renamed to expert_pairs. The index_select_out temporary
    would not compile either.
  - HIGH: an eager decode step with forced rows threw on the decode lane, which had no key scratch.
    Both lanes now have one.
  - HIGH: VDN fused-window planning threw; sage_attn_fp8_vdn_window now has a planning branch.
  - MEDIUM: background replays have their own queue and are promoted when their card accepts. One
    plan_card_accepts test serves all three callers. A refusing card's rebuilds are capped.
  - LOW: a step is bounded by slots x context; skipped background replays are asked again; a stage
    fails only when no card is left, counting background-failed ones.
  - kMaxDecodeRows (1 + max(kMaxDraft, kMaxForced)).
  Further audit rounds, each finding fixed:
  - 99914cb9: the VDN frame mean planned through StockReductionMirror; the probe's even remainder and a
    largest-eager-decode run; background replays get their own queue and a reserved worker.
  - fbbd7a1c: background-failed cards are kept, not pruned (pruning stranded them in plan_asked_); a
    stage fails only when none may still take it; the gate counts every busy worker.
  - 4b3d373e, c0c4378a, e0ae83fa, c4fb1536: `passing` is counted only past the permanent filters;
    idle-worker wakes chain; the tick does not start gate-held workers; a stage held only by refusing
    cards is logged once per hold, by kind.
  - Final audit clean. Bot: a13a0daa and 19e1b362. PostNotice owns its too-long fallback; onPosted is
    given the message id; the Info details are resent under a fresh result; /cmdlist pages.
- [x] **E3** Bot /current reply fails MESSAGE_TOO_LONG. Prod already runs the rich-message fallback
  (944a2a42, in prod's c0c3105d). The 34 RpcError lines in today's prod log are the refused first
  attempt the fallback still made each time (CallbackCmdInfo's edit). WRITTEN bot d438f094: one
  FoxTelegram.MessageLengthMax/FitsMessage, so a text that cannot fit goes rich with no refused attempt.
  It covers the Info button, notices and /current; /cmdlist and /admin reload use the same limit instead
  of 3900/4000. Test bot rebuilt and restarted. Prod takes it at the owner's restart.
- [x] **E4** Prod DB query timeout seen by the monitor. Findings:
  - The monitor's line-5 statement ('done30m') hit its own 10 s limit about ten times (17:31Z, 19:16Z,
    03:53Z among them). It is a 5,534-row primary-key range scan that takes 44 ms, so those were
    moments when the DB stalled, not a bad plan. The monitor keeps max_statement_time; nothing to fix
    in it.
  - Separately, the prod bot's Queue:List timed out twice (12-16 14:18:46 and 14:21:46 local, one page
    asking again) in its id scan. The pages' shapes (LoRA trainer {Status}, image browser {UID, Status},
    dashboard, inpaint {ID}) EXPLAIN onto idx7 or idx_uid_id. The failing request's filters were not
    recorded. WRITTEN bot (Queue:List logs the statement and its parameters on a timeout), so the next
    one names the shape. The admin image viewer's free Filters (Contains = LIKE '%x%') are the one
    unindexable family. Indexing them is prod DDL on a 35M-row table, the owner's call.
- [x] ~~**E5** glucose SIGTERM hung for the full 600 s stop timeout~~ both causes fixed (a56eafcd traces skip
  settled passes; placement no longer asks a lane another job reserves), recorded at 12-16 18:36.

- [x] **E6** (verified round 34, 12-17) Tiled VAE and upscaler plans keyed per size (found by round 32, 2026-12-17). Every tiled
  candidate is its own key (the tile edge and the batch are structure, key fields: §11), and the shrinking
  fallback offered each size its own edges (the longer side halved: 76, 38, 19, 9 at 1216 px), so a new size
  shared almost none of its keys: glucose round 32's 4 SDXL jobs made 224 vae_decode traces, 177 of them new
  keys ("no variant yet"), and 54 vae_encode; about 2 s of tracing per new size, never amortised (prod has 99
  TXT2IMG sizes a day, item 10). The same halving ladder was written four times (SDXL, LTX VAE, RRDB upscaler,
  vae_tile_halvings for MOSS, Anima, FLUX.2 and Z-Image). FIX (044fc12c, final form below): one tile_ladder
  (tile_starts.hpp), one fixed ladder of edges at most half the longest side down to the minimum, used by all four
  (vae_tile_halvings renamed vae_tile_ladder); SDXL's grid breakpoints (8-aligned edges where a tile row
  disappears) kept on top. Research: no published tiler derives its tile edges from the picture size; ComfyUI's
  VAEDecodeTiled offers tile_size in 32 px steps, 64-4096, overlap cut to a quarter of the tile when too large
  [docs.comfy.org/built-in-nodes/VAEDecodeTiled]; Tiled VAE (multidiffusion-upscaler, ComfyUI-TiledDiffusion
  tiled_vae.py, vae_optimize.py) picks from a fixed ladder per card memory (decoder 192/128/96/64 latent).  (The
  ladder's final form is below, AUDITS 55-56.) The symbolic tile (one key per batch and card, the tile a symbol: TileAxis
  over Dims, ceildiv by an expression, which ExprPool supports) is the further step; not taken now because the
  key count is already a small fixed set and the feather masks read the tile length as a number
  (make_feather_1d). AUDITS 55-56 (Sonnet): powers of two from at most half the side are coarser than the
  halving they replaced (64 where 76 was offered at a 152 side); a first fix raising the top above half the side
  (9689e1d1) offered rungs that save nothing (an RRDB tile padded past the whole picture; two tiles a side of
  nearly the whole side; SDXL's count-2 breakpoint already gives two tiles). FINAL: tile_ladder is the fixed
  ladder of powers of two and their halves again (1, 2, 3, 4, 6, 8, 12, ..., 64, 96, 128, 192: Tiled VAE's own
  decoder ladder), at most half the side (every rung cuts a side into three tiles or more, as the halving's first
  rung did with any overlap) and at least the minimum; neighbours 1.5x apart, finer than the halving's 2x; still
  one small set for every size. An RRDB pad that is no rung (10) starts at the next rung (12).
  AUDIT 57 (Sonnet): SDXL's grid breakpoints (8-aligned edges where a tile row disappears) were still each
  size's own numbers (2-4 unshared keys a size). Each breakpoint is now snapped up to its rung
  (tile_rung_at_or_above: the grid stays at that count or fewer, the tile at most 1.5x the breakpoint), so every
  SDXL candidate is a rung too and the whole candidate set of every family is one fixed ladder. Measured cost of
  the finer ladder per job (replica): SDXL 832x1216 decode candidates 16 against 15 before, MOSS/FLUX.2 3-4
  against 2, Z-Image 7-8 against 4, RRDB at 1024 px 12 against 6 (each also times its batch halvings), all
  shared across sizes, so R3's coverage fills once per rung instead of never. An RRDB input of 20-23 px (half
  its side under the first rung, 12) offers no tiled candidate (it had tile 10); such an input fits untiled on
  every card. AUDIT 58 (Sonnet): a request overlap under 8 let a snapped breakpoint reach rungs 1-7, under
  SDXL's encode minimum of 8 (the 8-alignment had kept that floor): breakpoints under the minimum are skipped.
  Snapping merges neighbouring counts (count 4 and 3 at a 120 side both reach 48) and drops a breakpoint whose
  rung reaches the side (100 at 120 becomes 128, a single tile): the coarser candidate set is the intent.
  To verify: round 34 (round 32's SDXL jobs and two more sizes), its vae_decode "no variant yet" count against
  round 32's.
  VERIFIED (round 34, build 38 = c2bd37de, glucose idle, 12-17): 6/6 jobs passed, 0 errors, 0 discards;
  vae_decode answered from templates 106 times (round 32: 21) with two sizes round 32 never ran (1216x832,
  1024x1536). The vae_decode keys on disk (197) split by structure the key carries on purpose per (card, tile,
  batch): the hires flag, the local flag and the source strides on the 5090; the count is bounded by the ladder
  and no longer grows with sizes.

## Open questions (each answered here, with its measurement, as it is settled)
Asked of the whole traces in logs/plan_traces (Glucose, 2026-12-16): 610 files, the plan-paths test's 420
(run acc2627a), the coverage run's 53 (e09c9c3c) and the video coverage run's 137 (6ea2e3a1). `qa`, `qsim`,
`qdet` and `qfix` were first run over the 420; `qsim` has been rerun over all 610 files (**4,396 traces, every
one exact, peak and pool**), and `qa`, `qdet`, `qfix` are being rerun (Remaining work 8); `qb` and `qc` were run
over all 610. Card index: cuda0 is the RTX 5090, cuda1 the RTX 5080 (CUDA orders cards fastest first, unlike nvidia-smi;
the daemon's "registering worker ... on cuda:0 (5090-1)" line is the authority) (13.1 says how traces are
captured, 13.2 how each question is run). **Every number below is current; superseded measurements are noted where they once stood.**

**Summary.** Answered: Q-A, Q-D, Q-E, and Q-H's direction (owner decision). Answered for the ops measured,
with named gaps: Q-B, Q-C, Q-F. Open: Q-G (ops never traced), Q-H's visual A/B, and the items in "Remaining
work" at the end of this section.

- **Q-A Attribution.** Is every allocation the storage of a tensor the allocating operator returns, so its
  formula can come from that tensor's layout (§5.3)?
  **ANSWERED: yes, every one.** `prove.py qa` over the 420 traces: 7,330,000 allocations across 31 ops
  (every SDXL, Anima, MOSS, H3 and LTX op traced, the ESRGAN upscalers, background removal). **Every
  allocation is `align512(elements x item size)` of a tensor returned by the operator that made it, or by an
  operator enclosing it** (a temporary a composite makes and returns from an inner call). None is
  unexplained. The asked bytes in a trace are already rounded up to 512 (the allocator's alignment).
  - **The allocator replay is exact, for every op:** `prove.py qsim` replays the engine's Meta allocator (512
    alignment, best-fit graph-pool slots, lora.cpp) from the traced sizes and reproduces the recorded peak
    AND pool of all 420 traces to the byte. (It replaces §1's first claim, made when the analysers numbered
    frees wrongly: the Meta allocator numbers allocations from 1, the hand-written ResourceLiveness plans
    from 0; read from 0, the 12-step SDXL denoise replayed to 54.2 GB live against its 230.8 MB peak. One
    parser, tools/testset/plan_paths/traces.py, now serves every tool.)
  - **Determinism:** 86 stages were planned on both of Glucose's cards. 61 pairs are identical event for
    event; all 25 that differ are 5080 against 5090 (card-dependent workspace sizes, e.g. 128 MiB against
    64 MiB, and LTX's streaming choice). No pair on one card model differed. The card model is in `PlanKey`
    (§5.6).
  - **Settings that leave a trace identical** (SDXL denoise, 640x768, 53,902 events): CFG 4 against CFG 1,
    no negative prompt against a short one, and the base pass of a job with hires against one without.
    Longer prompts, BREAK and AND change the trace (more chunks or conditionings: key structure).
- **Q-B Formulas for every op.** Is every allocation a formula in §5.1's language of the job's real inputs?
  **ANSWERED for every op measured at 4 or more sizes: yes, apart from library workspaces** (which come from
  the prepared operator, §5.3/§5.5, and are counted separately). `prove.py qb`, whose search covers §5.1's
  language: products of up to three size terms (each a size, or its floor or ceiling division by a
  constant up to 8,192), times an integer plus a constant, or a ceiling or floor division of such a
  product, or such a product plus a second term (`a x P + b x t + c`).
  - **Every allocation of every structure seen at 4 or more sizes fits (workspaces apart):** SDXL denoise
    (5,223 allocations, 8 sizes; e.g. the fused group norm's per-chunk statistics
    `[B, 32, ceil(C/32 x H x W / 4096), 3]`), H3 DiT (22,984), LTX DiT (61,334 allocations in such structures;
    192 more sit in structures seen at fewer sizes, not judged), LTX connect, H3 audio decode, MOSS text
    encode, and the decodes' structures that recur at 4 or more sizes (LTX VAE decode, MOSS VAE decode: sizes
    sharing one tile count; the tile grid across counts is Remaining work 3).
  - **Library workspaces are not formulas, and need not be:** e.g. SDXL denoise's one-dimensional byte
    buffers whose size jumps between geometries (10.5 MB, then 0 at the largest sizes): a kernel needing
    scratch at some geometries and none at others. They are `Workspace(operator use)` atoms (§5.1).
  - **Every miss examined was a missing input, not a missing formula:**
    - *MOSS DiT*: the cond sequence is exactly **`LH x LW + T_pos - 10`** (1048 at 512x512, 2578 with the
      long prompt, 5127 at 1008x1296) and the uncond `LH x LW + T_neg - 10`, checked by hand at 13 sizes and
      prompts. The trace header shows only the packed text tensor (41 = 34 positive + 7 negative), not each
      prompt's length: the symbols §7 already lists ("tokens per prompt").
    - *H3 DiT*: the sizes that did not fit at first (2929, 3484, 1708, ...) are **the 8,192-row chunk loop's
      last pass, `rows mod 8192`**, checked at all 19 H3 sizes and lengths (11,121 rows -> 2,929). Rows =
      video tokens + audio tokens (414, 810, 1,604 at 121, 241, 481 frames) + text tokens (14); sizes of
      1008x1008 and over run a base pass and a refine pass, each by the same rule. The header showed only
      the text input; with the row count as a symbol, 100% fit.
    - *LTX text encode*: its odd-numbered traces need the prompt's token count, which no symbol carries yet.
  - **Not yet measured:** tiled decodes and the upscaler (SDXL, Anima, H3 VAE decode, ESRGAN). The tool groups
    traces by exact operator sequence, and a tile COUNT that changes with size splits every size into its
    own group (H3 VAE decode: every size its own group; folding nested exact repeats merges lengths and
    same-shaped sizes but not the tile grid). The tile edges themselves (138, 202, 394, 522) are computed per
    job by plain code (§5.2a, §5.8), not fitted. See Remaining work.
- **Q-C Prediction at an unseen size.** Formulas fitted on all sizes but one, evaluated at the held-out size,
  the allocator replayed on them: is the peak never under the traced peak and at most 32 MiB over?
  **ANSWERED for every structure measured at 8 or more sizes: the predicted peak equals the traced peak to the
  byte, with one exception explained below** (`prove.py qc`; groups under 5 sizes are not judged, and 5-7
  sizes are printed as indicative only). Library workspaces (1-D byte `aten::empty` buffers) are taken from
  the trace, as the evaluator takes them from the prepared operator (§5.5); the tool counts them separately.
  Since 2026-12-16 (e46643aa) `qc` compares the pool as well as the peak, with zero tolerance (one byte under
  is "under"), and groups by card.
  - SDXL denoise, 12 sizes (4 with latents that are not multiples of 8): **12 of 12 to the byte, peak and
    pool** (rerun with e46643aa, cuda1: the 5080), 62,676 allocations of which 7,944 are workspaces from the trace. (With 8 sizes, all multiples of 64, 1000x1304 was 27 MiB under: from those sizes a ceiling
    and a floor division give the same numbers. Sizes that separate them fixed it. The design takes its
    roundings from the operator rules, not from a fit, and R3 traces the first job with a new value.)
  - H3 DiT fl2va nvfp4, 11 sizes at 121 frames: **11 of 11 to the byte** (152,592 allocations); ref2va, 8 sizes:
    7 of 8 to the byte, the 8th 10.4 MiB over (inside the bar).
  - LTX DiT: **1,176 of 1,176 held-out predictions to the byte** (every structure seen at 24 sizes). LTX
    connect 50 of 50; LTX VAE decode's main structure 23 of 23; LTX text encode's even traces 23 of 23.
  - **Rerun with e46643aa (peak AND pool, zero tolerance, split by card), 2026-12-16:** H3 DiT 19 of 19
    held-out sizes ok (fl2va 11 of 11 to the byte with 11,000 of 152,592 allocations workspaces from the
    trace; ref2va 7 of 8 to the byte, the 8th +10.4 MiB on both peak and pool, inside the bar; all cuda0, the
    5090). LTX DiT **1,568 of 1,568 to the byte on peak and pool** (98 structures at 15 or 17 sizes on cuda1,
    the 5080: the card split gives each structure fewer sizes than the earlier 24, and every one still
    passes).
  - **Small groups (5-7 sizes):** LTX VAE decode's later traces gave two predictions over the bar (+40.8 and
    +98.4 MiB, over, so safe, but outside 32 MiB). H3 audio decode (5 sizes) gave one prediction 146.3 MiB
    UNDER after the symbols were widened (it was 5 of 5 exact before): with more candidate symbols and only 4
    training points, a wrong formula fits. **This is the fitting tool's limit, and the reason the design
    never fits:** its formulas come from the operator rules (§6), checked by R1/R2 on every trace, and R3/R4
    compare a template with a full trace before it is used. For the tool, a verdict needs 8 or more sizes,
    and any "under" is checked by hand.
  - Not yet measured: across video LENGTHS at one size (241 and 481 frames were traced at 4 and 3 sizes, 361
    never), across text lengths (every H3 and LTX DiT trace has the same short prompt: 14 H3 text tokens),
    across step counts (the sets run 1-2 steps; prod runs 8 for video and 20-50 for pictures), MOSS and Anima
    DiT with per-prompt token counts, tiled decodes. See Remaining work.
- **Q-D Loops.** Are the repeated stretches balanced, as `plan_repeat` requires (§5.2a)?
  **ANSWERED: three kinds exist, and §5.2a holds the first two.** Balanced (every pass leaves live bytes
  unchanged); growing by the same bytes every pass (tile results, saved hidden states, per-block caches:
  e.g. SDXL VAE decode 280 growing against 435 balanced); and structural repeats whose passes allocate
  different sizes (different blocks of one shape, streamed weights), which are not loops and are replayed.
  The 12-step SDXL denoise repeats one stretch of 26,696 parser events (operator starts and ends,
  allocations, frees: 320,862 in the whole trace) 11 times; its 12th step differs.
  - **The exact loop shortcut:** the allocator's state at a pass boundary (live bytes, peak, pool, the
    free-slot multiset, the live allocations' sizes) stops changing after 1 to 3 passes; from there every
    pass is the same transition, so evaluation replays passes until the state repeats and skips the rest.
    **Verified exact (peak and pool to the byte against the whole trace) on every trace of every op where a
    loop settles: 0 failures** (`prove.py qfix`). A free of an allocation made in a skipped pass frees the
    matching allocation of the replayed passes, lined up from the loop's end (LTX DiT's loops free two
    passes back; the first check's 2 failures were it lining them up from the start).
- **Q-E Branches.** Is each local branch's condition a formula of the sizes?
  **ANSWERED: yes, for every branch the traces show** (read in the code each split leads to):
  - **NVFP4 padding** (nvfp4_native.cpp:101: pads when `rows != padded_rows || cols != padded_cols`), the
    commonest branch in the LTX and H3 DiT traces (§1: 1,151 `zeros` stretches): `rows mod 128 != 0`, a
    modular fact (§5.1); `cols` is a weight's width, a per-model constant, so its test is constant per key.
  - **H3 row chunks** (minimax_h3_dit.cpp, `kH3RowChunk = 8192`): `rows <= 8192` runs whole, otherwise
    `ceil(rows / 8192)` passes with a shorter last one (`rows mod 8192`, Q-B).
  - **The MOSS DiT's split at 1536x1024 and 2048x2048**: the first-block cache's chunked mean (fbcache.cpp
    `mean_abs`), `step = max(1, floor(2^24 / per_row))` (5,461 rows at width 3,072), chunked only when
    `rows > step`, `ceil(rows / step)` passes with a shorter last one; its `count / rows` weight is a value
    read (`Dim::scalar()`).
  - **Tiling candidates:** the list is computed by plain code per job (§5.2a).
  - **Library kernel choices** (which attention kernel, how many key splits: attention_plan.cpp picks splits
    by occupancy in floating point from the card's SM count) are made inside the operator's preparation for
    the exact geometry; their allocations come from the prepared operator (§5.3, §5.5). This is also why
    traces differ between the 5080 and the 5090.
  - **Veda (H3 sparse attention) is the one exception:** it picks its tile plan in floating point (h3_veda.cpp:
    the plan nearest the grid's log aspect ratio, a floored budget, rounded fractions per row), and the plan
    sets the sparse index tensors' shapes. **Veda keys are served by the exact tier** (`templated()` false
    for a key with Veda on) unless its planner is rewritten in integer arithmetic. Veda is configured on
    Glucose only (`veda_models`, one model); Sucrose and Maltose do not run it.
  - **Value reads (found reading the H3 DiT; added to S1 and §5.2):** model code reads sizes to compute tensor
    VALUES as well as shapes (`frame_grid` takes `sqrt(h x w)` for RoPE coordinates; RoPE frequencies,
    timestep tables, scales). Under S1 as first written each would record an equality guard and pin the
    template to one size. **`Dim::scalar()`** returns the number with no guard. Sound on Meta: contents do
    not exist and a scalar argument never sets a shape (§6 takes sizes only from shape arguments); its
    `ScalarValue` type keeps it out of shapes at compile time (S1), with R3 as the backstop.
- **Q-F Evaluation time.** Does evaluating a template and replaying its simulation take at most 2 ms (§12)?
  **Measured, as a bound on the replay's cost, not yet the evaluator's** (tools/testset/plan_paths/evalbench.cpp, since deleted,
  Glucose, -O2, median of 20; every allocation's size from a synthetic formula of the same shape,
  `K x ceil(h/8) x ceil(w/8)`, then the allocator replayed over the WHOLE event list, no loop skipped):

  | Largest trace of | Allocations | Engine's linear slot scan | Ordered multiset of slots |
  |---|---|---|---|
  | SDXL denoise (12 steps) | 31,173 | 1.8 ms | 2.1 ms |
  | Anima DiT | 30,784 | 1.4 ms | 1.4 ms |
  | MOSS VAE decode | 10,910 | 0.38 ms | 0.52 ms |
  | LTX VAE decode | 2,423 | 0.07 ms | 0.09 ms |
  | H3 DiT | 124,386 | 47.6 ms | 9.7 ms |
  | LTX DiT | 171,784 | 11.8 ms | 13.6 ms |
  | H3 VAE decode | 668,838 | 42.5 ms | 30.1 ms |

  With the exact loop shortcut (Q-D), the share of events still replayed is 41% (SDXL, 12 steps), 5.6% (H3
  DiT), 11.7% (LTX DiT) and 11.5% (H3 VAE decode, measured on the OLD unequal tiling: to be measured again on
equal-stride traces, Remaining work 2). Scaled by that share, with the ordered multiset: about
  **0.9, 0.5, 1.6 and 3.5 ms** (with the linear scan the H3 DiT would be 2.7 ms). **The design's one
  simulation uses the ordered multiset** (§5.3): best fit picks the smallest free slot that fits, and slots of
  equal size are interchangeable, so both give the same peak and pool. Against today's 0.3-6 s full trace every
  row is 20x to 4,000x faster. **What this does not yet show:** the bar in §12 is the 99th percentile of the
  real evaluator (guards, arms, the operator cache, building the plans) with loop skipping in the replay;
  scaling by the share of events assumes the cost per event is unchanged, which slot-scan cost need not be;
  R3's signature (§4) adds a cost per evaluation. All are Remaining work 2. The H3 VAE decode projects over
  the bar (3.5 ms, old tiling); with equal-stride tiles its outer row loop is skipped too (§5.2a nested
  loops), which the old tiling's unequal rows prevented. The design is not signed off until every op meets
  the bar.
- **Q-G Coverage.** Every model and op in its common shapes.
  - **Coverage run** (`tools/testset/plan_paths/coverage.jsonl`, run e09c9c3c): **16 of 16 jobs passed, 53
    traces.** SDXL at 776x1048, 1008x1296, 880x1168 and 1040x720 (latents not multiples of 8); MOSS and Anima
    at 1008x1296, 880x1168 and 1040x720 (the plan-paths test's 1000x1304 failure was that size not being a
    multiple of 16: the test's request, not the plan); ref2va text, video and image-to-video at 416x512,
    536x536 and 640x352 (the ref2va fix 0a304c2e confirmed on Glucose); LTX at 640x352 and 768x448.
  - **Video coverage run** (`tools/testset/plan_paths/coverage_video.jsonl`, run 6ea2e3a1, from prod's shapes;
    prod in the shape snapshot: H3 3,026 videos, LTX 1,401, lengths mostly 121, 241 and 481 frames): **41 of
    41 jobs passed.** H3 fl2va nvfp4 at 10 prod sizes at 121 frames, 4 of them at 241 and 3 at 481; LTX nvfp4
    at 10 prod sizes at 121, 3 at 241 and 3 at 481; ref2va at 8 sizes.
  - **Never traced, and why:** Z-Image (every Glucose card denies it: `deny_capabilities` includes `zimage`,
    so the plan-paths test's 14 Z-Image jobs were refused, "lane denies op zimage_init_latent"); the embedder
    (Glucose has no vision encoder configured: "this burrow has no vision encoder"); the tagger (its 4 jobs
    ran, but its plans are built by the seat sizing, outside the plan builds that write trace files:
    scheduler_driver.cpp:1375 and h3_resource_plan.cpp:700 open the trace scope). Training is on the exact
    tier (§7) and needs no template; the other three do (Remaining work 6).
- **Q-H The H3 VAE decode's tiles (found 2026-12-16 while testing H3).** §5.8 first modelled only tiled loops
  whose tiles are all alike. The H3 video VAE (minimax_h3_vae.cpp) tiled differently:
  - `decode_tiles` runs a 2-D grid whose tile body **depends on the tile's position**: it blends with the row
    above only when `i > 0` and with its left neighbour only when `j > 0`, and stashes tails (clones) for the
    next row and tile only when it is not last in its row or column: first, interior and last kinds per axis.
  - Its old `split_tiles` made **unequal overlaps**: it spread the slack over the seams in whole latent cells,
    so the first `units mod (N - 1)` seams were one cell (16 pixels: H3's `vae_ratio`) wider than the rest.
    The stashed tails and blends then differed in size from seam to seam, so interior passes were NOT
    identical in shape and `plan_repeat`'s requirement failed.
  - Row tails stay live across the whole next row, and `decode_temporal` wraps the grid in a temporal chunk
    loop (two splits per chunk when `token_drop > 0`).
  - It is the op with the most allocations (2.1 M over the test) and the only one over the 2 ms bar (Q-F).
  Two ways were weighed: (1) model the grid as it was, with the seam overlap as a per-pass binding taking two
  values (pixels unchanged, a more complex template), or (2) move it onto §5.8's one `tile_starts` rule
  (equal stride, the last tile moved back to end on the edge), which changes decoded pixels near seams.
  **OWNER DECISION 2026-12-16: way 2, "acceptable if visual testing shows no quality loss".** If the A/B
  shows a loss, way 1 is used instead. Status: the shared `tile_starts` (include/foxburrow/tile_starts.hpp,
  used by tiled_vae.cpp and the H3 VAE) and the H3 change are committed (04269546, 6716034f); both halves of
  the A/B have run (Remaining work 1 has the measurements). **With equal stride a tile
  axis has four kinds, not three:** the first tile; the repeated middle (every seam 64 px); the tile before
  the last, whose stashed tail and trim use the LAST seam's overlap, which is wider (`extent - tile` is not a
  multiple of the stride in general, so the last start is moved back and that seam overlaps 64 to
  `tile - 16` px); and the last. With 2 tiles an axis has two kinds (the first tile stashes the last seam's
  tail); with 3, the middle tile is also the one before the last. (SUPERSEDED 12-17 by E14: the template
  does not hold the counts 2, 3 and 4-or-more as conditions of one key; under five tiles each count is its
  own exact loop and H3's decode keys each axis's exact tile count.) Each seam's overlap is a binding of its
  body (`split_tiles` gives one per seam). A 2-D grid is the product of the two axes' kinds. The wider last
  seam also makes the last tail clone larger, so the A/B records each decode's planned peak and time as well
  as its pixels.

**Remaining work before the design is complete** (each item is recorded here when it is done):
1. **Q-H visual A/B** (tools/testset/plan_paths/h3_tiling_ab.jsonl: tenErosMaxCompact, prod's H3 model, 8
   steps, 121 frames, 5 prod sizes including 1008x1008). The running build, which predates 04269546, twice
   (proves generation is deterministic, so only tiling differs), then the equal-stride build at the same
   seeds; the planned peak and the decode time of each H3 VAE decode compared too; frame-by-frame
   difference over the whole frame and in the seam strips, and still frames side by side for the owner.
   *Determinism: DONE.* Runs a5aa59b7 and 3853071e: all 5 videos' decoded frames identical (PSNR infinite on
   Y, U and V); 3 of the 5 files differ only in the container, not the pixels.
   *Code audit of 04269546 (2026-12-16):* the canvas offsets sum exactly to the extent at every length, every
   start is on the 16 px lattice, no overlap reaches the tile size, and tiled_vae.cpp's starts are unchanged.
   **One quality risk:** when the last tile sits less than 64 px past the one before it (decode extents of
   464, 480, 496, then 656, 672, 688 px and every 192 px on), that middle tile writes only 16-48 px, so its
   64 px head blend is cut short and a faint step can appear at that seam. The OLD split had the same kind of
   cut (at 464 px it used overlaps of 160 and 144 with a middle tile writing 112 px against a 160 px blend),
   in different places. The A/B therefore includes such sizes: 440x648 decodes at a height of 672 (a 32 px
   last gap), and 864x480 (h3_tiling_ab_short_seam.jsonl) at 864 x 480, a 32 px last gap on both axes. If the
   seam shows there, the fix is in `split_tiles`, not `tile_starts` (the canvas decodes have no such cut).
   Minor findings fixed in 6716034f.
   *Equal-stride runs (2026-12-16, fd47004a and eff409ef, against a5aa59b7 and a613099f):* all 6 passed.
   Whole-video PSNR against the baseline: 536x536 38.7 dB, 704x416 37.9, 488x592 38.9, 440x648 39.3,
   864x480 38.9; 1008x1008 identical, because a two-pass canvas snaps to multiples of 64 and decodes at
   1024, where the old split already gave equal starts (0, 192, 384, 576, 768). The difference is spread over
   the whole frame and follows edges (mean 1.4-1.8 levels away from every seam against 2.0-2.5 in the seam
   bands): any change makes H.264 choose differently everywhere, so most of it is the encoder, not the tiles.
   **Seam steps** (the jump between neighbouring rows or columns at a tile boundary, divided by the mean jump
   of the 16 rows around it; measured on the two sizes whose canvas is the request itself, 704x416 and
   864x480, since a snapped canvas is cropped): at ordinary 64 px seams old and new are equal (within 0.03).
   At 864x480's short seams the new split's ratio is slightly higher (row 192: 1.09 against 1.01; row 224:
   1.08 against 1.03; column 608: 1.20 against 1.10), and at the old split's own short seam (row 112) the OLD
   was higher (1.32 against 1.20). The 4x close-up of the short seams (frame 57) shows no visible step in
   either. **Measured: no visible quality loss; slight measurable steps at short seams in both splits, in
   different places.** The owner's visual judgement of the stills is what closes Q-H. Not yet recorded:
   the decode's planned peak and time (item 1's last part).
   **CLOSED (owner 12-17 ~20:20: "h3 tiling was decided, use the new one until I've seen issues. its not an open
   item").**
   *OWNER 12-17 (~19:00): "i cant see video right now, just go with it and I'll compare when it hits prod."*
   Equal-stride tiling ships; the owner's own comparison on prod output is the visual check. The planned peak
   and decode time are read from /plan (h3 vae_decode) on prod traffic.
2. **Evaluation time, measured properly** (Q-F): evalbench extended with loop skipping, real formula
   trees from a trace, guards and arm selection, reported at the 99th percentile; the H3 VAE decode with
   equal-stride tiles included. The bar is 2 ms at p99 (§12).
   *Redesigned and WRITTEN (12-17):* a bench over synthetic formulas measures a model of the evaluator; the
   engine's own evaluator on prod-shaped jobs is the true measure. plan_stage times each template answer (its
   variants evaluated until one applies: guards, formulas, arm selection, loop skipping and the replay) into a
   per-(family, op) histogram of geometric buckets (1.25x from 10 us: the quantile an upper bound at most 25%
   high, never low; the scheme of HdrHistogram [G. Tene, hdrhistogram.org] and Prometheus histograms
   [prometheus.io/docs/practices/histograms]); GET /plan reports the cache's counts and each op's count, p50,
   p99 and max. PlanCacheStats had no consumer before (it has one now). evalbench.cpp and prove.py's `dump`
   (its only feeder) deleted. Measured with the targeted tests: every op's p99 read from /plan.
3. *P3 CLOSED 12-22 19:13 (held boot d19f49de, 2.9 h from cold, E32 deployed: moss_vae_decode 0 discards, R3
   2.9% -> 0.8% -> 0.8% of runs an hour at 3,887 and 6,904 runs/h, under the 3.5-4.3% the pre-E32 warm boot held
   at like traffic; its keys saturating, +80, +36, +14 an hour).*
   **Tiled decodes' prediction** (Q-B, Q-C): the tool must fold the tile grid (first, repeated middle, last
   per axis) so traces of different tile counts compare; then SDXL, Anima, MOSS, H3 VAE decode and ESRGAN
   are predicted at held-out sizes, and LTX `decode_tiled` and the upscaler by their own count formulas (§5.8).
   *Tool WRITTEN (12-17):* prove.py's folded(): every tandem repeat (repeats(), innermost inside each kept
   pass too, so a 2-D grid folds per axis) folded to its first pass, one middle pass and its last pass (two
   stay two: the cases 2, 3 and 4-or-more), each allocation keyed by its place in the folded structure, the
   later middle passes' allocations on the first middle pass's keys. qc groups by the folded signature and
   fits per key (the largest of the allocations a key stands for, so never under any of them), then expands
   the prediction back over the held-out trace's own tile count and replays it. Traces of different tile or
   loop counts now compare. Measured with the new traces.
   AUDIT 13 (12-17, Sonnet; 0c27761b): no HIGH. Fixed (MEDIUM): the fold now runs in rounds until one folds
   nothing, so a grid whose row period repeats() misses (its candidates are the commonest gaps, where the
   column period dominates) folds its columns first and its then-identical rows next, and every trace of
   one grid reaches the same form; keys whose aliased loop passes asked different bytes are counted
   (`varied`, a size growing pass by pass that one formula of the sizes does not hold; qc predicts them at
   the largest, qb counts them apart); qb moved onto the folded keys (one grouping, folded_groups, and one
   per-key aggregation, keyed, shared with qc), so Q-B and Q-C judge the same populations; a (model, card,
   op, position) whose traces split over several folded structures is printed. (LOW/NIT) the memo holds
   its traces (no id reuse); the warning's flag always defined; headers say folded allocations;
   docstrings.
   *Checked on the existing traces (12-17, seconds):* Anima VAE decode at 152x104 and 128x192 latents fold to
   one structure (1,080 allocations to 1,015 keys). Over 14 files per op, the folded structures equal the raw
   ones (Anima 2, MOSS VAE decode 6): MOSS's differ by more than a count. Its top repeat is the tile pass
   (count 2 at 48x40 and 76x52, 3 at 64x64), and the pass itself changes length with the size (35,726,
   32,190, 39,262 and 40,534 tokens: inner loops of 8 against 16 passes fold, but count-2 loops and the
   untiled tail after the grid do not). These are the template's separate cases by design (2, 3, 4-or-more),
   each needing its own 5 or more sizes in the new capture.
4. *P3 CLOSED 12-22 11:13 (held boot 75495ecd, 9.4 h: H3 and LTX ops 0 discards; R3 0-1 traces an hour on the
   H3 ops, LTX's under 3% of runs in its busiest hour).* **Video lengths:** prod uses four length classes (121, 241, 361, 481 frames; 361 is never traced yet).
   Trace H3 and LTX at all four at 8 or more sizes each, plus four more lengths of the model's `8k + 1` form
   (e.g. 49, 81, 161, 201) so a held-out length has 8 lengths behind it; predict each held-out length.
5. **Token counts:** MOSS and Anima DiT with per-prompt token counts as symbols (the tool must take them from
   the job); LTX text encode's odd traces with the prompt's token count; H3 and LTX DiT across prod's text
   lengths (H3 280-760 tokens: the row count, and so `rows mod 8192` and the NVFP4 padding, depend on it).
6. **Q-G:** the embedder and Z-Image need a burrow whose config serves them (Glucose's does not), or a
   Glucose test config that allows them; the tagger's seat sizing must open the trace scope. Then every
   question on them. Whether any burrow serves Z-Image decides whether it needs a template at all.
   **CLOSED 12-17 (round 38/38b/38c):** glucose given the embedders ([dirs] embedders, maltose's files,
   sha256-verified): qwen3_text and gemma4_vision templated with 0 discards after E8; bgremove one exact plan;
   Z-Image and Flux unused (owner), so no template needed until one is served.
7. **Code audit** of commit 04269546: DONE (see item 1); its minor findings fixed in 6716034f.
8. *P3 CLOSED 12-22 11:13 (held boot 75495ecd, 9.4 h: h3_audio_decode 0 R3 traces for 8 hours, ltx_vae_decode
   0-3% of runs, 0 discards).* **Reruns with the corrected tools:** `qc` on H3 and LTX with the pool and the card split: DONE (Q-C);
   `qsim` over all 610: DONE (4,396 of 4,396 exact); `qa`, `qdet` and `qfix` over all 610: running; H3 audio decode and LTX VAE decode's
   later traces (5-7 sizes today: one 146 MiB under, two over the bar) traced at 8 or more sizes and settled.
9. **Step counts and samplers:** the sets run 1-2 steps; trace SDXL, Anima and MOSS at prod's 20/30/40/50
   steps with each sampler class and cache interval, and video at 8, and confirm loop skipping (Q-D) and
   prediction at each.
10. **R3's cost and the branch counts against prod traffic:** replay prod's shape snapshot (sizes, frames,
   tokens, steps per family) through the verification signature (§4 R3): each symbol's real domain, the full
   traces each key needs before its entries and coverage are met, how many jobs in a day still bring a new
   entry, and the arms and variants per region (§5.2a), against the limit of 8 variants.
   *Measured 12-17 (prod, read-only: the last 35,000 queue ids, 2026-12-16 04:49 on, FINISHED jobs):*
   TXT2IMG 24,370 jobs (99 sizes, width 464-1920, height 512-1808; 21 step values 1-50; 7,856 hires jobs with
   57 hires sizes and 3 hires step values; 10 samplers; 75 models), IMG2IMG 4,421 (88 sizes, 17 step values),
   VIDEO 866 (84 sizes, 8 steps always), UPSCALE/BGREMOVE/EMBED one shape each. Replaying the arrival order
   through R3's symbol rule (each symbol inside its verified range with min(8, legal) values verified; latent
   sides as symbols; steps keyed, one key a step count; identical bindings answered by the memo first): the
   busiest key (TXT2IMG, 20 steps: 12,490 jobs, 48 distinct bindings) needs 25 full traces, 3 of them in the
   day's second half; 30 steps 15 (2); 50 steps 15 (1); IMG2IMG 20 steps 17 (0); hires TXT2IMG 15 steps 13
   (3); video 24 (6). Keys whose traffic never shows 8 values of a symbol (5,129 jobs in a day, e.g. TXT2IMG
   45 steps: 8 bindings, 4 widths) trace once per distinct binding, then the memo answers: the exact tier's
   cost, never more, and correct (coverage unproven means traced). Coverage persists in the store, so these
   are first-day counts. The division entries, loop count classes and the variants per region need the
   traces themselves: the daemon now counts every full trace by its reason's kind and every discard by its
   kind, per op (GET /plan `full_traces`, `discards`), which answers the rest on real traffic: glucose's
   tests now, the fleet once the owner rolls it out.
   AUDIT 14 (12-17, Sonnet; 44302e25, a8664084): no HIGH. Fixed: (MEDIUM) the exact tier's traces counted
   too (a new binding, an unshared key, the periodic check), and every count moved to where the trace starts,
   inside the single flight (one count a trace run, not a job waiting on it); the discard kind capped at 48
   characters; the header says what is counted and that exact-by-design keys are not discards; a due check
   that also lacks coverage is documented as counted under the coverage; qb's varied keys in their own column,
   out of the verdict. Kept: folded_groups prints its notes once a question (one question a run).
   AUDIT 15 (12-17, Sonnet; 314689e4): no HIGH/MEDIUM; locks (mu_ a leaf, once() runs its build unlocked),
   the memo-hit return before the count, captures and types verified. Fixed: the full-trace kind capped at 48
   characters like the discard kind; qb's docstring. Kept (intended, documented): a trace that throws is
   counted (traces started).
11. *P3 CLOSED 12-22 09:13 (held boot 75495ecd, 7.4 h: h3_vae_decode 0 discards, R3 0-1 traces/h, 96% of runs
   untraced).* **Nested loops and H3's temporal chunks:** capture equal-stride H3 VAE decode traces (the A/B build) and
   run `qfix` on them (§5.2a nested loops); confirm the temporal chunk loop's first, middle and last bodies
   (§5.8).
12. *P3 CLOSED 12-22 09:13 (held boot 75495ecd, 7.4 h: denoise_base 0 discards, R3 0.0-2.2% of runs an hour,
   91% untraced).* **Workspaces in the tool:** `qc` takes 1-D byte `aten::empty` buffers as workspaces by shape (12.7% of
   SDXL denoise's allocations); classify them from the trace's operator records instead (inside a library
   operator's planning scope) so a formula buffer of that shape is fitted, not exempted.
   *WRITTEN (12-17):* the trace file had no record of a library operator's use (begin_use/end_use go to the
   PlanTrace, not the whole-trace file), so MetaOperatorPlanningScope::workspace now writes its allocation
   inside an operator record `fb::workspace|i<bytes>` (PlanStructureScope::Workspace, RAII: closed even when
   the allocation throws; PlanStructureScope::ended shared with the observer's end callback). prove.py's
   workspace_allocations() takes the allocations made under that record; qc predicts them as the prepared
   operator's (the traced bytes) and qb counts them as such; the 1-D-byte `aten::empty` shape rule is gone
   from both, so a formula buffer of that shape is fitted. Needs traces from the new build (with the tests).
   AUDIT 10 (12-17, Sonnet; 40bdb958, cf889553, 1276d7a5): no HIGH/MEDIUM. Fixed: efficient attention's
   backward byte workspace (attention_plan.cpp, made outside scope->workspace()) marked with the record
   directly (not through workspace(), whose library_workspace_bytes training's graph storage would add on top
   of the pool already holding it); ~Workspace never throws (a close that cannot be written marks the trace
   broken); prove.py warns once when traces predate the record; item 13's checks widened to reshape, expand,
   zeros and full. Kept: blind op/end pairing (shared by every prove.py walker, the file is balanced).
   AUDIT 11 (12-17, Sonnet; cd2c3599): no HIGH/MEDIUM. Fixed: §13.2 no longer points at the deleted
   evalbench/dump; evaluations that found no variant are timed too (`unanswered`); a variant's first
   evaluation (operator preparation) documented as measured; NaN-safe bucket test; the histogram key built
   before mu_; the route's banner and header comments placed right; include order.
   AUDIT 12 (12-17, Sonnet; 9b51e3c7): no HIGH/MEDIUM. Fixed: the old-trace warning fires only on 1-D byte
   buffers without the record, worded "may predate"; a Workspace begin that fails half-written marks the
   trace broken; the timing key copied at both sites, never moved. Kept: the backward record is not a
   PlanTrace Workspace atom (training plans are exact-tier; it was not one before either).
13. **`Dim::scalar()` misuse test** in §12's safety tests: a scalar routed into a shape fails to compile, and
   a deliberately unchecked path is caught by R3.
   *Compile half WRITTEN (12-17):* concept-based negative checks (a requires-expression inside a concept
   makes an ill-formed expression a false constant rather than an error: [expr.prim.req], the standard
   library's own test idiom) in src/plan_access.cpp, compiled by every build: ScalarValue converts to no
   integer and no Dim, and Shape{}, fb::empty, fb::view and fb::narrow refuse it, each beside a positive
   control (Dim, int64) so a check broken for another reason fails rather than passing.
   *R3 half DONE (bf936e48, 12-17):* plan_rules_check safety (d): a size read past every accessor (x.sizes(),
   the read plan_size_check refuses in src/ and so the one it could miss) records neither guard nor formula; the
   template traced at n = 6 applies at n = 40 with the number frozen, R3 asks that binding verified (outside the
   verified range), and R4's comparison against the n = 40 trace finds the frozen bytes under the real ones. The
   accessor's read is the positive control (R4 finds nothing). PASSED (8 safety checks, 0 failures).
   AUDIT 54 (Sonnet): R4 is one-directional by design (an answer over the trace's by up to 32 MiB is accepted,
   being safe), so the case now runs both directions (7a84ce4c): traced at 6 and asked 40, R4 refuses; traced at
   40 and asked 6, R4 accepts the safe over-answer; asked 64, past every verified value, R3's range rule traces
   it in full and R4 refuses the frozen number there. So an unchecked read can over-reserve below its traced
   value and is caught at the first binding above it. PASSED (0 failures). Item 13 closed.
**STATUS 2026-12-17 16:05 (glucose serves prod again; owner: "real prod traffic will test it soon enough",
"don't waste too much time with synthetic workload tests, focus on proving only the paths you aren't confident
with yet"; never restart a burrow serving prod).** Items 3, 4, 5, 8, 9, 11 and 12 ask how well templates PREDICT
held-out shapes. Correctness never rests on that: every template answer at an unverified binding is traced in
full and compared (R3, R4; proven by plan_rules_check safety (d), item 13), so a poor prediction costs a trace,
never a wrong plan. What those items measure is therefore the verification cost and the discard rate, and the
daemon counts exactly that per op on real traffic (GET /plan: `full_traces` and `discards` by kind, answered
p50/p99/max: items 2 and 10). The record: tools/testset/plan_paths/plan_snapshot.sh (a background task; never a tmux session, owner 12-17) appends
glucose's /plan every 10 minutes to logs/plan_snapshots/10.0.2.50.jsonl. Each item closes when that record (glucose
now, the fleet after the owner's rollout) shows its op's discards at zero and its full traces settling as R3's
coverage fills; a discard is a defect fixed at once (as E1's addmm_ was). Offline captures (plan_trace_dir needs a
restart with a test config) run only in a window the owner gives. First reading (16:00, 5,043 evaluations since
the round-31 restart, all prod tag jobs): tag tagger:jtp3_hydra p50 0.048 ms, p99 0.048 ms, max 0.136 ms, one full
trace (a new binding), 0 discards, 0 failures. Item 6: the tagger is covered (that key, live); Z-Image is unused
(owner: "we dont use zimg or flux right now", so no template is needed until it is served); the embedder
(qwen3_text, planned through shared_model_plans) is served only by maltose, carbohydrate and maltose-gpuvm (prod
DB, last 40,000 queue ids: 774, 4,162 and 562 EMBED jobs), none of which runs this build yet: it is covered by
those burrows' /plan once rolled out.
*Round 32/33 (glucose idle: workers.enabled = 0, no tag traffic since 16:00; build 31, no restart; sets
fb_round32_prodpaths.jsonl, fb_round33_fixed.jsonl), the paths never proven:* 10 of 10 jobs ran (two first
failed on the test lines: a hires line without its output size, and res_multistep, which Anima does not offer;
hires output is 1280x1856, the target snapped to 64). Item 4: H3 and LTX at 361 frames (536x536) ran. Item 5:
H3 at prod's 8 steps with a 520-word prompt ran. Item 9: SDXL at 30 (DPM++ 2M), 50 (Euler A), 20 (dpmpp_2s_a),
25 (Heun, hires 1.5x, 15 hires steps), Anima at 30 (Euler A) and 20 (DPM++ 2M), MOSS at 40 ran. 0 [error]
lines, 0 discards, 0 failures in /plan. Answered p99: sdxl denoise_base 1.26 ms, denoise_hires 1.71, vae_decode
0.56, h3_audio_decode 1.90 (under the 2 ms bar). Full traces by kind as R3 asked them (sdxl denoise_base: 3
division entries, 1 symbol's values; denoise_hires and vae_decode: a symbol's range). Found: E6 (tiled plans
keyed per size), fixed.

*Round 37 (build 43 = e3550705, glucose idle, 12-17 18:33-18:37; fb_round37_prodmix.jsonl: 80 SDXL jobs drawn
from prod's Illustrious size and step distributions, prod_shapes_2026-12-16.tsv, samplers Euler A / DPM++ 2M /
Euler 6:3:1, random order, two workers), items 2, 3, 9, 10 on a prod-shaped mix:* 80/80 passed, 0 [error] lines,
**0 discards in every op** (denoise_base, denoise_hires, text_encode, vae_decode: no template answer ever under its
trace). denoise_base by quarter of the run: 16 template / 14 trace, then 29/2, 28/2, 27/4: templates answer from
the second quarter, every one still verified (R3 asks 8 values of each symbol a key; 80 jobs spread over sizes,
steps, three samplers and two cards fill no key). Refusals ("no variant applies", 22) are structural and add
variants: region guards, and the convolution algorithm making one workspace more or fewer at a geometry (a
kernel choice: §4, the variant does not serve it). Cost while R3 fills: a denoise verifying trace 1.27 s
(98 of them, 124 s over the run's two lanes), vae_decode 12 ms (1,100), so a job on a key R3 has not covered
pays about a second of planning on top of its seconds of work; it ends per key as coverage persists in the store
(first-day counts, item 10 above). Template evaluation p50 3.6 ms live (the idle-clock effect, A4). Item 10's
remaining question, how fast prod's own traffic fills the keys, is read from glucose's /plan snapshots once it
serves prod.

14. **Feasibility of the build-time pieces:** the `GenerateParams` X-macro migration (about 100 members,
   §5.6) and the AST check's accessor list run over today's src/ (how many reads it flags, which files the
   exclusion list needs).
   *ANSWERED (read 12-17):* the X-macro migration was superseded by P1a (aggregate_fields counts, the
   GenerateParams plan-class list checked against the struct); the AST check is built and runs in every
   build (tools/plan_size_check: clang-query over the sources, plan_size_check target). Item 14 closed.

Owner's orders, 2026-12-16:
- "Re-assess the entire plan system as it exists now across all families."
- "The entire plan system should become a single unified class or set of classes, abstracted enough that it
  can be used for all families we support."
- "Plan big, run small > I don't like this, don't do this. The whole point is to minimize H2Ds by allowing to
  keep small weights on cards, and jobs have to fit in tight constraints on limited, cheap consumer GPUs."
- "Always build the BEST version, regardless of your personal cost or development cost."
- "It doesn't have to be EXACT exact just like, within a few dozen mb."
- "Don't make it runtime dynamic or it'll get really weird." (Nothing in this design is tuned at run time.)
- "Very well, so we build it ourselves."
- "WRITE the DESIGN. THE WHOLE DESIGN, WITH NO OPEN QUESTIONS, PENDING RESEARCH ITEMS, BUILT ONLY FROM THE
  BEST BLEEDING EDGE SCIENCE."
- "You should have cited the research you used in the original design!" "IN THE DESIGN FILE." (The Sources
  list at the end; every row of §2 cites it.)
- "We're still discussing, don't start working until I've signed off on the design!!"
- "Don't show me the design again until every question is answered. SAVE EVERY DISCOVERY TO THE DESIGN FILE
  IMMEDIATELY."
- "I don't want you to build most of it to learn near the end that it chokes on one vital thing." "Test the
  things you need to know to increase that confidence level."
- (2026-12-16, during the build) "They need to be targetted tests." Each fix is tested by a targeted set (only
  the jobs that exercise it: tools/testset/target_*.ini); the full canonical set runs only at milestones.
- "MOSS stage is marked exact-only before the mask code, so it never becomes a reusable template > isn't this
  a BAD thing?" A degradation (exact-only, a discarded template, a fallback) is a defect, never "safe".
- "You have to be building the PERFECT and BEST version of this."
- "Do not leave open items. If you find an issue or bug, stop everything and fix ALL issues before the next
  build and tests." "Tests running while bugs exist are wasted."
- "And do not bypass or work around issues; you must always be working FORWARD to the best possible design."
- "These rules must also go into the design file." "You keep ONE design plan file with ALL tasks required to
  complete the current work." The TASK LIST at the top of this file is that list.
- On Q-H: "b is acceptable if visual testing shows no quality loss."
- "Make sure the design file includes instructions on how to do these tests and what info is needed in the
  future when we add new model families." (§13.)
- After the third audit pass: "Once the last audit is fixed, start building. Build it IN FULL, in a single
  pass, auditing at milestones, only building [when finished]." (Sign-off to build: §11's order, one pass,
  a code audit at each milestone, no check builds.)

This design replaces section 1 of plan-builds-loader-2026-12-16.md.

## Contents
0. Duplication search
1. What exists and what it costs (measured)
2. Research and measurements behind the design
3. The mechanism
4. Soundness: why a wrong plan cannot be used
5. The components
6. Shape rules: every operator the engine calls
7. Every family
8. Kept on disk
9. What is deleted
10. Decisions and their reasons
11. Order of writing
12. Tests and acceptance
13. How to run the proofs, and what a new family needs

## Build progress (updated at every commit; the owner ordered the build 2026-12-16)

Files (flat in include/foxburrow and src, `plan_` prefix, all in foxburrow_core):
- DONE `plan_expr.hpp/.cpp` (§5.1): ExprPool, hash-consed nodes in dependency order, normal form, two-phase
  checked evaluation (atoms after the replay), interval + modular analyzer, `restore` for §8.
- DONE `plan_dim.hpp/.cpp` (§5.2): ExprContext (thread-local, per-trace generation), Dim (guards at the
  caller's code site via `__builtin_return_address`, `value()` pins, `scalar()` -> ScalarValue,
  `traced_value()` for the plan system's own checks), Quantity.
- DONE `plan_trace.hpp/.cpp` (§5.3): PlanTrace = ExprContext + shadow layouts (TensorImpl -> Layout of Dims,
  weak-ref validated) + RecordFunction observer (outermost ruled operator owns the call; only operators that
  touch a Meta tensor are ruled, so CPU sigma tables beside a trace are not the plan's) + R1 + R2 attribution
  through the Meta allocator's Allocation (lora.cpp: `plan_link`, `delete_allocation`, `traced_allocation_id`)
  + operator uses with Workspace atoms (meta_operator_plan.cpp `workspace` calls `note_workspace`) + repeat,
  region and guard events.
- DONE `plan_rules.hpp/.cpp` (§6): rules for the 135 operators the 2026-12-16 traces ran. Finding: a
  composite that computes shape integers from sizes (linear, matmul, flatten, expand_as, meshgrid, repeat,
  narrow) needs its own rule, or its nested view would pin the product (S2); the design's transparent list
  named linear/matmul/meshgrid/expand_as transparent, and they are ruled. Dim wrappers hand their Dims to
  the next rule through a stash (`stash_shape`, `stash_dim`), cleared after each ruled operator.
- DONE `plan_template.hpp/.cpp` (§5.4, §5.2a): PoolSimulation, PlanField X-macro, PlanDraft, the compiler
  (loops as head / one middle body / tail; frees as references), Replay with exact middle-pass skipping,
  `evaluate`. Whole-trace variants (at most 8) stand in for regions/arms for now.
- DONE `plan_operator.hpp/.cpp` (§5.5): register_operator_kind, the 4,096-per-kind LRU, `OperatorUseScope`
  (the use stays open while the operator's own Meta execution makes its workspaces in native order) and
  `trace_use` (its short form). `PreparedUse::choice` is the kernel choice; a variant declines a geometry
  whose prepared operator chooses otherwise, or makes another number of workspaces (zero-byte ones counted in their place since E30).
- DONE `plan_cache.hpp/.cpp` (§5.6): PlanKey, memo with generations, R3 entries and coverage, R4 one-sided
  comparison, periodic checks through DeferredPlanChecks, R5 discards to the exact tier, one build per key.
- DONE `plan_store.hpp/.cpp` (§8): build hash, flocked per-build directory, FBPL frames, background writes,
  validated decode (format 3). Configured at startup beside the other per-host tables.
- DONE `plan_access.hpp/.cpp` (§5.2, §5.4): fb::dim/shape/numel/stride/raw_size, Dim-taking wrappers
  (view, reshape, expand, unflatten, repeat, narrow, slice, empty, zeros, ones, full, randn, arange, pad,
  interpolate), plan_repeat/plan_region, output_bytes, the one finish_trace, draft_of.
- DONE library operators through operator uses: convolution, attention (Math/Empty backends fail a recording
  trace: plain-size loops), NVFP4 linear.
- FINDING (12-16): every custom kernel's Meta branch that sizes its outputs from plain integers
  (`at::empty(x.sizes())`, `shape = x.sizes().vec()`, `{rows, cols}` from `size()`) would be explained as a
  constant and pin the template; R3/R4 catch it (sound) but the key ends exact-only. Each such branch is
  converted to fb:: wrappers. Sweep in progress: fused_norm done; int8_convrot, fp8_quant, anima_fused,
  group_norm_nhwc, moss_kernels, train_*, and the model files' Meta branches next.
- AUDIT 12-16 (steps 4-5): fixed — nonzero across skipped passes, memo nonzero/traced, deferred checks,
  stats lock order, exact tier generations, loop validity pre-pass (Rel reach, pins per structural
  position), evaluation throws never discard, checking reset on failure, self-check outside the lock,
  duplicate variants, atom-free sizes/counts/guards/geometry, decode structure validation, store fd and
  writer teardown, OperatorUseScope on throw, field ranges, one LruMap (memo, operator cache).
- OWED for §9 (duplication the audit found): lora.cpp's and resource_liveness.hpp's best-fit pools become
  PoolSimulation; model_cache.cpp's residency list may use LruMap where its semantics allow;
  ResourcePlanCache (and its promise/future build and check bookkeeping) is deleted for plan_cache.
- DONE sweep of the kernels' Meta branches: fused_norm, fp8_quant, int8_convrot, anima_fused, group_norm_nhwc,
  moss_kernels, nvfp4 quant. Sage (`"sage"` use) and reductions (`"reduction"` use) are operator uses; the
  reductions' three storage walks (Meta replay, ResourceLiveness, workspace peak) are one `walk_storage`.
  Training kernels (train_loss, train_adapter_gemm) stay plain-int: training is the exact tier (§7).
- FINDING (12-16): a preparer runs Meta operators of its own (the reduction preparer builds a Meta iterator)
  while the model's PlanTrace records on the same thread. `PlanTracePause` (plan_trace.hpp) hides them;
  `prepare_use` runs every preparer under it and MetaAllocationTracePause.
- DECISION (12-16, §5.7): `PlanRequest` IS the PlanFamily interface. Its key and symbols are `spec`, its
  `trace` and `finish` are the two hooks, and `templated` is `templated()`. A virtual class beside it would
  be a second copy of the same contract, so no plan_family.hpp is written. A family's site builds a
  PlanRequest and calls plan_stage.
- DONE audit 2 fixes (12-16): CUDA C++20; zero-byte workspaces are constant 0 and not in a use's list (SUPERSEDED by E30: inside a use they keep their place); per-kind
  `UseContext` in the operator cache key (convolution: kernel_tuning measuring); `PreparedUse::funding` as
  the `Funding` atom (attention's lse entry funds its own workspace); aten::unflatten transparent; free
  ranges bound per free on one loop; an R3 throw ends its check; `PlanDraft::get` (retained input adds to the
  field's expression); `PlanTrace::explain_internal` (an operator's own temporary explained by its known
  layout: convolution's normalised input and weight copies); `body_of` registers a scope with its own
  alignment and pool; template entries in an LruMap (2048, reloaded from the store); exact hits counted.
- DECISION (12-16, F9): a template's Peak and Pool atoms are the scope's whole-run figures. An alternative
  finished while its scope keeps allocating for another is evaluated at least as large as traced (sound,
  one-sided); families give alternatives their own scopes where the excess matters.
- DONE helpers (12-16): `fb::meta_input` (a plan's input sized by symbols, checked against the real input),
  `fb::plan_chunks` (a chunked loop as a repeat; the chunk itself may be a formula), `fb::exact_only` (a path a
  template does not cover sends the key to the exact tier: Veda, VDN, attention's Math backend).
- DONE H3 DiT on Dims (minimax_h3_dit.*): the pack's sizes and segments are Dims, `build` makes the segments
  from their structure (text runs, conditioning, audio, video) instead of scanning contents, the row loops
  and head loops are `plan_chunks`; Sage3 likewise (one FP4 quant helper; the head chunk is a formula); the
  pipeline reads the pack's Dims with `value()`.
- FINDING (12-16, out of scope, owner told): VDN's kernels (h3_vdn_kernels.cu) have no Meta branch and
  `tconv_act2` requires CUDA, so planning H3 with the VDN INI switch on throws. VDN is off in prod.
- DONE (12-16) the size-read AST check (S1): tools/plan_size_check/size_reads.query and check_size_reads.sh,
  the ALL target `plan_size_check` over `FB_PLAN_CHECKED_SOURCES` (a stamp per file). It fails on a plain
  `.size(`/`.sizes()`/`.numel()`/`.dim()`/`.nbytes()` read outside fb::; TORCH_CHECK reads are allowed;
  clang-query gets `-Wno-error` (the gcc flags' -Werror diagnostics are not ours). CUDA files are not parsed
  (the .cu sites were converted by hand). Checked: the H3 DiT, audio VAE, video VAE, latent upscaler, text
  encoder and Qwen3.
- DONE (12-16) `fb::weight_sizes` / `weight_bytes`: the explicit plain read of a weight's or host tensor's
  layout (loaders, host preparation), a constant of the key; never for an activation.
- DONE (12-16) `TileAxis` / `tile_axis()` (tile_starts.hpp: extent, tile, stride, count, start, length,
  last-seam overlap as a formula in the count, never the traced pass) and `fb::plan_tiles` (the tiles before
  the last one repeat, the last on its own). The H3 video VAE's `split_tiles` is deleted onto it; SDXL's
  tiled_vae.cpp moves onto it with SDXL.
- DONE (12-16) `PlanRequest::tensor(name, t, key_dims)`: the listed dimensions are key counts (a structural
  size: a latent's frame axis, a picture's patch grid), the rest go through `size`.
- DONE (12-16) every H3 op templated: the audio VAE, video VAE (decode tiles through plan_tiles), latent
  upscaler (on Dims, so the second-pass DiT template follows the base size) and the text encoder (the vision
  tower's grid and the visual rows are key counts, the text pieces and positions symbols; the planner traces a
  Meta copy of the prepared text). Qwen3 is on Dims, which every Qwen3 family inherits.
- DONE (12-16) duplication: one `rotate_half` / `apply_split_half_rope` (rope_ops.hpp) replaces six copies
  (Qwen3, Qwen3.5, Gemma 3, Gemma 4 text and vision, H3 vision); the H3 text and VAE layer norms lose their
  hand-written Meta branches (the installed native_layer_norm kernel is the one copy).
- DONE (12-16) audit 3 fixes: R3 coverage read errors name the reason; the H3 planner rewrite compiles by
  construction. To verify at the first build: the CUDA sources at C++20 under -Werror.
- DONE (12-16) shared key helpers: `LayoutHash::add(header)` / `add(Weights)` (every tensor's name, shape,
  dtype, in name order); `PlanRequest::size` (S3 as one rule: 0 and 1 are key counts, anything else a symbol)
  and `PlanRequest::tensor` (dtype, rank, contiguity in the key; each size through `size`), read back in the
  trace with `PlanSize::in` / `dims_of`.
- DONE (12-16) H3 on plan_stage (h3_resource_plan.cpp): typed keys (layouts of the DiT, LoRAs, adaLN grid,
  upscaler, Veda predictor, VDN files; the settings that pick code; sampler class, step count, which sigmas
  are zero). The DiT is templated: its inputs are `meta_input`s at the symbols, its pack is built on Meta from
  the symbols (text run ends, LT/LH/LW, audio length, reference grids), the weights load under
  PlanTracePause + MetaAllocationTracePause (constant work, never in the stage's pool, as before). The video
  VAE decode, image encode, audio decode and text encode followed onto templates (entries below). `prewarm_h3_dit_resource_plan` and
  its stage wiring are deleted. `h3_keyframe_frames` is the one copy of the keyframe rule.
- DECISION (12-16): the short-video "stay resident when it fits" rule and the retained-component identity
  are per job and run in `finish`; `placeable_vram` (a live card figure) left the key. The trace always
  returns the resident alternative first and the streamed ones after it.
- DECISION (12-16): H3's step count is a key field, not a symbol. FBCache's warmup and final-step rails and
  the samplers' first/last-step branches make the passes differ, so the step loop is not one repeated body;
  the step counts a burrow sees are few. Revisit when the samplers' loops are `plan_repeat`.
- RULE (12-16): a plan object handed to `draft_of` must stay alive until the family's trace callback returns,
  and two alternatives' plan objects must be alive at the same time (their addresses identify their uses).
- DONE (12-16) SDXL on plan_stage (sdxl_resource_plan.cpp): the denoise keyed by the UNet layout, EVERY
  SdxlTuning field (a static_assert on its size forces a new field into the key; the old key missed sage,
  fp8_conv, int8 and the GEGLU interleave), the checkpoint markers, sampler and schedule, steps, the cache
  rails and the plain prompts' encoded structure; CLIP by the encoders' layouts and the chunk structure; the VAE
  per (tile, batch) candidate (bindings) by the VAE's layout. `DenoiseTemplateKey`, the shared templates, the
  string keys and the SDXL stages' per-attempt caches are deleted; one `sdxl_denoise_is_plain`; one
  `key_prepared_inpaint`. All three on the exact tier until their code is on Dims.
- DECISION (12-16): SDXL requests that are not plain (regional, scheduled, composable prompts; sources, masks,
  variation) re-derive their structure from the prompt text and the pictures inside the forward. Their key
  carries a digest of the text and settings (`PlanKey::digest`, exact tier: over-specific, never wrong) plus the
  prepared inpaint's box and sizes (a full-resolution crop follows the mask's content). Typing that structure
  is later work.
- DECISION (12-16): the SDXL VAE plan uses the one finish_trace arithmetic; its old builder counted the
  output inside the activation as well (twice).
- DONE (12-16) audit 4 fixes: `fb::count_work(compute, invocations)` is the one way a Meta branch counts its
  work (an operator use of kind "work", so templates re-count it at the evaluated sizes; direct additions to
  the scope's plan stayed at the traced size); the S1 check covers headers (`FB_PLAN_CHECKED_HEADERS`) and
  `sym_nbytes`/`is_same_size`/`Storage::nbytes`; `FB_PLAN_SIZE_CHECK` ON/OFF/AUTO; `PlanDraft::kNotSet`.
- DONE (12-16) nn layers on Dims (no_init_layers.hpp, inline on every family's traced path; S1-checked):
  `QuantAct::sizes` is a Shape, the GEMMs reshape through `fb::gemm_rows`, the fp8 convolution's output side
  is a Dim formula, `fb::is_contiguous` / `fb::sizes_text`; the Meta layer/group norm branches are gone (the
  installed native kernels are the one copy). SDXL UNet: attention, transformer, upsample (target a Shape,
  nearest through fb::interpolate), stream binding.
- FINDING (audit 5, 12-16): a built plan holds AttentionPlan/ConvolutionPlan objects bound to a device index,
  and the key names the card model; the memo and in-flight builds are therefore keyed per card index (two
  identical cards each get their own), while templates and the store stay per model (a variant is evaluated
  for the asking card).
- DONE (12-16) audit 5 fixes: `plan::memo_layout` / `layout_of` (a layout hash remembered per owner object
  through a weak reference: the SDXL UNet's module build, the VAE/CLIP/H3 headers and LoRAs once per source,
  not per placement pass, which answers the earlier TO MEASURE); untemplated keys take no template entry or
  store read and keep their own memo (per-job digests do not evict templates); exact-tier memo hits log at
  debug; "work" registered at startup; SdxlTuning's field count checked by aggregate initialisation; the live
  sage/probe settings in the denoise key; the VAE key's request size and strides; rope products sequenced.
- DONE (12-16) audit 6 fixes: GroupNorm stages a contiguous copy on Meta as on CUDA (the installed kernel
  requires it); `fb::is_contiguous` guards each symbolic size's "is it 1" (contiguity ignores size-1 strides);
  `layout_of(Weights)` keyed by the tensor count; `fb::gemm_rows` takes a Dim and `fb::leading_rows` is the
  one row count (fp8_quant, int8_convrot, nvfp4); `plan::conv_output_side` the one convolution side (the rule
  and the fp8 eligibility); `apply_rotated_rope` (Gemma 4 vision); the header regex escapes every
  metacharacter. NOTE: the layer/group norm Meta kernels now count a "work" launch in every plan (CUDA's
  launch); stored variants of an earlier build never meet it (the store is one directory per build).
- DONE (12-16) SDXL code onto fb:: reads: sdxl_components (weights through fb::weight_*), the sampler, the
  VAE attention; the tiled VAE is one `tiled_pass` core (decode and encode were two copies) on TileAxis with
  `fb::plan_tile_groups` (row-major groups of a two-axis grid) and `fb::count_forwards` (forward_count as a
  formula); its Meta replay skips are deleted (§9). One `StreamedBlockSequence::exact_tensors` replaces three
  copies of the exact-representation block binding (UNet, SDXL VAE, Qwen VAE).
- DONE (12-16) SDXL templated: the VAE (tile and batch are KEY fields, not bindings as §5.2a first said:
  TileAxis takes them as constants; width and height are symbols of modulus 8; the source a meta_input) and
  the plain denoise (the latent's sizes come from the width/height symbols through `metadata_latent_hw`; the
  encoded conditioning is the job's own tensors, so its sizes are key counts beside the chunk counts). Non-plain
  denoise stays exact (digest key). `build_init_noise_for` takes a Shape. The SDXL sources (unet, sdxl_components,
  pipeline, sampler, sdxl_helpers, tiled_vae, vae) are S1-checked.
- DECISION (12-16): §5.2a's "tile and batch as bindings" is amended: a value the model code uses as a constant
  of its loop structure (a tile edge, a group size) is a key field; each (tile, batch) candidate is still its
  own lookup, so a size with 9 candidates and one with 15 share their stored plans.
- DONE (12-16) LTX onto plan_stage, exact tier: one typed PlanKey per op (the weights' layouts through the
  shared `plan::key_source`, the LoRAs through `plan::key_loras` (H3's loop, now shared), the stage inputs'
  sizes, dtypes and strides, the request fields `geometry_for` and `sample_dit` read, the LTX settings). The
  component keys (contents, the stage's model reference) moved to `finish`, per job; the graph alternative
  carries its capture layout's hash to finish (`ltx_graph_content_key(weights, ComponentPayloadHash)`; the
  string form hashes the layout first, so the runtime and the plan name the same component). LTX's own
  `finish_trace` copy and the VAE builder's arithmetic copy are gone (fb::finish_trace). `PlanKey::real`.
  The CFG scale is not keyed: it only multiplies; the negative branch follows the context's rows.
- NOTE for templating the LTX DiT: the graph alternative's capture-layout hash is the job's sizes, so a
  templated key must call fb::exact_only when `choices.graph`, or the hash must become a formula.
- DONE (12-16) every remaining site onto plan_stage, exact tier: the image family (Anima, MOSS, the diffusion
  text encoders; typed prompt layouts, schedules, regions, source picture, masters; the job's settings only for
  the replays that read it), the standalone models (`shared_model_plans` takes named counts, ModelPlanShape),
  training (`train_plans`: keyed by the stage id and the card's identity, which keeps the per-stage scope its
  own cache had, plus each site's fields typed). `generate_plan_signature` became the typed
  `key_generate_request`. Shared: `plan::key_content`, `plan::drafts_of`, `PlanRequest::tensor`/`key_layout`,
  `fb::meta_like` (nine copies). Training's AnimaEncoderResidencyMemo (a cache over a cached plan) removed.
- DONE (12-16) §9 deletions: `ResourcePlanCache`, `shared_resource_plans`, `SharedPlanName`,
  `Stage::cached_resource_plans`, `Stage::resource_cache_`, `generate_plan_signature`, the LTX and LTX VAE
  `finish_trace` copies. PlanWorkerScope and DeferredPlanChecks stay: plan_cache's periodic checks use them.
- DONE (12-16) §9: the upscaler's tile geometry is one `rrdb_tile_grid` (the forward, its canvas estimate and
  its plan: three copies before); the RRDB planner's own group skip became fb::plan_chunks(InPlace) and its
  arithmetic fb::finish_trace (it counted the output inside the activation too). ConvolutionPlan's
  workspace_limit/tuned and LinearPlan::workspace_limit removed.
- DONE (12-16) §9: one allocation simulation. plan::PoolSimulation (pool_simulation.hpp; free slots an ascending
  vector whose capacity covers every slot, so an owned free never allocates or throws) is what the Meta
  allocator (MetaAllocationTraceState in lora.cpp), ResourceLiveness and the template evaluator count with:
  three best-fit copies before. The Meta allocator rolls its charge back if recording the allocation throws.
  The training segment schedule and validation replays share SettledReplays (meta_pool_state.hpp).
- DONE (12-16) §9 "per-builder finish_trace arithmetic": the seven Meta-trace builders that still wrote their
  own output/pool/activation (bgremover, gemma4 vision, the Anima and MOSS image plans, three training plans)
  call fb::finish_trace (outputs counted per storage, once). The ResourceLiveness builders (text embedder,
  image-family text, SDXL text, tagger) count analytically with no Meta trace and keep their own lines.
- DONE (12-16) audits 7 and 8 (every finding fixed): the exact tier checks its memo as the old shared cache did
  (a plan worker re-traces at the first reuse, the 64th for a build of 1 s or more, then every 64th; a mismatch
  unshares the key: every later job traces its own) and refuses a traced plan carrying host owners; training's
  per-stage keys (PlanRequest::per_stage) sit in a memo of their own and are never checked; keys gained the
  LTX request's eta (ltx_eta_for, now exported), MOSS's fbcache settings, edit layout and adapter, the LTX
  inputs' storage bytes, the connector's sage flag, a full-res inpaint's request size; plan::key_file (one
  memoised header hash for a weights file named by a setting: H3 upscaler and VEDA predictor, LTX upsampler);
  fb::exact_only's trace fails by design (PlanTrace::failed_by_design, DiscardReason::ExactByDesign) and is
  logged at info, not counted as a failure;
  plan_repeat's InPlace skip only with a pooled trace (meta_pool_active); PoolSimulation::allocate strongly
  exception-safe, the evaluator's release checks the free list's bound, the Meta allocator's rollback lowers
  the peak back (cancel); pick_rrdbnet_tile_size on rrdb_tile_grid (the fourth copy); one
  ResourceLiveness::finish for the four simulated builders (the tagger's library workspace was counted twice:
  in the simulation and in library_workspace_bytes); every non-MOSS text stage goes through the one
  diffusion_text_resource_plans entry (the Anima text plan was cached and traced under two keys).
- DONE (12-16) LTX VAE decode on Dims and templated (§11): ltx_vae.cpp is a checked source (S1), with
  video_frames.hpp a checked header. Spatial sizes are fb::dim; the frames, channels and batch are the key's
  (fb::raw_size, as H3's). The windows in time are fb::plan_time_windows, a new primitive beside plan_chunks
  (window k from k(window - 2 halo); the last window's length a formula of the window count; the window
  length max(2^30 / frame bytes, 4 halo) a formula of the spatial sizes; "fits one window" a guard).
  decode_tiled's core-and-halo grid is two nested plan_chunks (rows, columns: the core's start and length;
  every window the same shape), the in-place crop a plan_repeat over the frames, PixelNorm's Meta output
  fb::empty. The planner looks each tiling candidate up on its own (LtxVaeTiling in the key, ltx_vae_tilings
  per job), templated on the latent's h and w and the crop's height and width; a strided latent and the
  guide encode stay exact. The VAE's Meta module is built once per planning call (LtxVaeShape).
- DONE (12-16) audit 9 (every finding fixed): the exact tier's check compares remembered against fresh with
  its own PlanComparison (kExactComparison: only a fresh plan larger than the remembered is a mismatch;
  compare_plans names its two sides), counts every use on any thread, checks first at the second reuse, keeps
  unshared keys for the process (and a late build never re-remembers one); the MOSS key takes the replay's
  own moss_edit_available(); key_file stamps a file by device, inode, size, mtime and ctime; the unused
  pick_rrdbnet_tile_size and its two estimates are removed.
- DONE (12-16) audit 10 (every finding fixed): LTX's three builders no longer add their inputs' bytes to
  retained_input_bytes (Stage::resource_plans_for_inputs adds every input's storage per job: LTX counted it
  twice since 09-14), so the strided-input storage keying and plan::spans_storage are gone again (strided_tensor itself was replaced by fb::input_layout, B8/B9); the VAE's
  Meta module is built under PlanTracePause + MetaAllocationTracePause (constant work, as H3's DiT load); the
  image encode's input is keyed once; RepeatPasses::InPlace allows a result made by the first pass (that pass
  always runs and changes the pool); PixelNorm's Meta branch reads no plain sizes; moss_edit_available never
  throws (error_code); key_file's message without strerror.
- DONE (12-16) LTX DiT and connectors on Dims and templated (§11): ltx_dit.cpp, ltx_pipeline.cpp,
  ltx_latent_upsampler.cpp and fbcache.cpp are checked sources (S1). sample_dit makes every tensor at
  LtxPipeline::LatentDims (lt, lh, lw, blh, blw, audio: the job's Geometry at run time, the symbols in a
  trace); the conditioning token count is a Dim through the blocks. One TokenRows replaces the I2V split's
  four copies (the blocks' adaLN, the AV block's, the cross-modal modulation, the output modulation, now one
  output_modulation); one expand_batch the batch broadcast's six. The feed-forward's token slices are
  plan_chunks; the first-block cache's mean (fbcache.cpp mean_abs, every family's) is plan_chunks, so the
  H3/MOSS/Anima templates follow its split too. The DiT key: the latent sizes, audio latents and context length
  are symbols, the guide's packed length their formula; width, height, frames and fps leave the key (the frame
  rate only scales the rotary's values); the schedule's branches (which steps end at sigma 0, which add
  ancestral noise) are a choice, the ladder's values arithmetic (LtxPipeline::stage_sigmas, now the sampler's
  one copy). The graph alternative calls fb::exact_only (its pool is named by the capture layout, the job's
  plain sizes); an uncapturable Meta trace skips the layout reads. The connectors are templated on the
  context's length. Weights load under PlanTracePause + MetaAllocationTracePause after the planning scope is
  up (the NVFP4 residency choice asks it for the card); the streaming block measurement likewise.
  LtxConnectorImpl::forward_av (declared, never defined) is removed.
- DONE (12-16) LTX text encode on Dims and templated (§11 item 5's "LTX text encode with the prompt's token
  count"): gemma3_encoder.cpp and ltx_text.cpp are checked sources (S1). Gemma's attention, masks and rotary take
  the padded length from the embedding (fb::dim) and the real-token suffix as a Dim; a plan's trace passes Meta
  stand-ins for the prepared host tensors (LtxPromptTensors: the prepared tensors at run time, of()). The key:
  each prompt's padded length and real-token count are symbols, the embedding's width and the masks' layout
  structure. LtxTextEncoderImpl::encode_context is the one copy of the stage's positive/negative join (the
  stage and its plan each had one). The streamed projection's Meta path sizes its result by Dims.
- DONE (12-16) audit of the LTX text templating (8d1f3b8a), every finding fixed: `aten::tril_` is ruled
  (Gemma's sliding-window bias, prompts padded past 1024 tokens, failed every such trace); Gemma's device copies
  of a plan's Meta stand-ins are clones (transfer_prepared_tensor is the identity on Meta: the copies were
  uncharged); the streamed projection's Meta tiles are one plan_chunks repeat (96 unrolled passes); the
  negative join decides each prompt's padding once; the mask's contiguity is keyed; one real-token check.
- DONE (12-16) audit of the LTX DiT templating (319977ee, bcc687c4), every finding fixed: a Dim handed to spdlog
  (no formatter: ltx_pipeline.cpp did not compile; Dims are logged as `.scalar().as_scalar_argument()`, the MOSS
  reference log too); the generic retained-input term aligns each storage as the removed LTX term did; the MOSS
  edit-adapter probe logs each distinct read fault once (it still answers "absent", which the plan keys read);
  fbcache's chunked mean accumulates in place (each middle piece frees only its own: the template serves every
  piece count); an LTX trace that reads the CUDA-graph capture layout is the exact tier's; finish_trace's
  unused retained-input parameter and the unused interleaved rotary removed.
- DONE (12-16) audit of the FLUX.2 VAE strips (83ec74b8) and the LTX text fixes (fa9439bb), every finding fixed:
  an exact plan's in-place loop skip took the FIRST pass as the one standing for the rest, but a first strip
  has no halo above it (its temporaries a row short): the first pass now always runs and never stands for the
  others (plan_repeat); row reads carry the reader's own first/last (a Strip), not a guard comparing sizes;
  flux2_vae.cpp, moss_dit.cpp, qwen35_encoder.cpp and row_streaming.hpp are S1-checked; the mask contiguity
  key dropped again (the trace and Gemma both require a contiguous mask: the key changed nothing).
- DONE (12-16) audit of the MOSS DiT and Qwen3.5 conversions (ea589c5b, 5ced94d6, 2499fa4a), every finding fixed:
  the video encoder's own retained-input term removed (Stage::resource_plans_for_inputs counts every input:
  the frames were counted twice); Qwen3.5's token count is checked against its ids before the Meta branch,
  without a guard; caller invariants turned TORCH_CHECK in this work are plain exceptions again (LTX image
  encode, MOSS reference latents, LTX real tokens): gpu_runner reads a c10::Error as the card's, so a
  withdrawn job's missing preparation was charged to the card; such checks read sizes as traced
  (plan::traced_values), recording no guard. A configured MOSS edit adapter that is missing is logged too.
- DESIGN (12-16) MOSS templating (§11 item 5, MOSS):
  - **Templated ops:** text encode (each prompt's token count a symbol: the packed text's length and every
    prompt's offset are formulas of them), DiT base and hires (the latent's sides and the prompts' counts),
    VAE decode (the latent's sides), hires encode (the upscaled picture's sides), init latent from noise and
    hires latent (the request's latent sides, and the hires target's, as symbols). **Exact tier:** every
    op that reads a CPU-prepared source picture (reference encode, enhance encode and source, inpaint encode,
    init latent from an image, the decode's full-resolution inpaint paste) and a DiT with reference pictures
    (the reference pass is counted once per stage, not per forward: below).
  - **One source of sizes in the stages:** the stages read the latent and hires sides and each prompt's
    length and offset through MossPipeline::Impl, which holds the request's values at run time and the
    trace's symbols in a plan (`MossStageSizes`); every other size is read from the stage's inputs (Dims).
  - **The step count stays a key constant and the replay stays two steps (four with the first-block cache).**
    Its work is scaled to the full run in the plan's `finish` (PlanRequest::finish runs on every answer, a
    fresh trace's and a template's alike, so both scale the same numbers the same way): the draft carries the
    replay's own compute and invocations and, as its forward count, the replay's DiT forwards (a key constant);
    finish multiplies by full forwards / replayed forwards and sets the full forward count. Scaling inside the
    trace (as before) would break every template: evaluation replaces the uses' traced share of compute by
    the evaluated uses' (plan_template.cpp), so a pre-scaled number mixes scaled and unscaled parts. With
    reference pictures the replay's once-per-stage reference pass is not scaled: that path keeps the in-trace
    formula and is exact.
  - **The builder returns drafts** (MossPipeline::resource_plans): each tiling candidate is its own
    MetaAllocationTraceScope; the streamed alternatives copy the resident draft and change plain fields only;
    a pending merge raises the activation through draft.set (plan::max), never behind its expression.
  - **Keys:** the image family's width/height counts and the generic input keying are replaced, for templated
    MOSS ops, by the symbols above; the tiling candidates (a list computed per job from the sides) are key
    counts; the latents' batch and channels are key counts.
- DONE (12-16) MOSS templated (the 12-16 MOSS design): MossStageSizes (moss_pipeline.hpp) holds the request's
  patched latent sides, its hires target's patched sides (/16; the VAE's /8 sides are twice them, so no
  modulus) and each prompt's tokens, with offset(i) the prefix sum; MossPipeline::request_sizes is the one
  source of the run's, Impl::plan_sizes the plan's (every stage reads sizes(req)). Stages on Dims: text encode
  (packed [1, Σtokens, hidden]), patch/unpatch, init latent from noise, the sampler's per-prompt conditioning
  and bias, the decode (its tiling guard), hires latent and encode. The source-picture paths call exact_only.
  resource_plans returns drafts traced into the caller's deque (each tile candidate its own scope, the loads
  paused); a denoise draft keeps its replay's compute, invocations and forwards, and the plan's finish scales
  them (scale_denoise_plans), but with reference pictures the builder scales in the trace (exact tier).
  The family planner (moss_template_inputs) decides per op which sizes are symbols and the inputs' sizes in
  them, checks those against the stage's real inputs (a mismatch: logged, exact), and keys the rest
  (unused sizes as counts, the decode's pass, the text width, dtypes and ranks, the VAE tile list);
  key_generate_request and key_moss_text leave the sizes out for it. decode_pastes_inpaint is one test for
  the stage and the planner. moss_pipeline.cpp joins the S1 list: its weight, bake and host code read
  through the weight readers. The pixel-ceiling probe reads the drafts' plans (bytes only).
- DONE (12-16) Anima model code on Dims: the Cosmos DiT (attention views, patch embed returning Dim grid
  sides, both RoPE tables via fb::arange/zeros/expand, the adapter's pad to 512 a guard, unpatchify) and the
  QwenImage (Wan) VAE (attention block, resample via fb::interpolate nearest and fb::pad, the T=1 tests as
  guards). Regional cross-attention calls exact_only (its masks are host tensors at the job's grid); the
  training live-block probe reads raw sizes only when probing. Both files join the S1 list.
- DESIGN (12-16) Anima templating (§11 item 5, Anima). The design includes searching every bit of code for
  duplication and correcting it: the family planner's MOSS template description (moss_template_inputs, its
  symbol/key/meta-input code) becomes one routine both families use, each family giving only its sizes and
  its inputs' shapes in them.
  * AnimaStageSizes {grid_h, grid_w, hires_grid_h, hires_grid_w; qwen_tokens[], t5_tokens[]}: the patch
    grid (latent / 2; the latent is snapped even, so the grid is exact), the hires grid (hires pixels / 16,
    from width·hires_upscale as stage_esrgan_upscale computes it, one helper), each prompt's Qwen3 and T5
    token counts (offsets are prefix sums, PreparedAnimaPrompt order). AnimaPipeline::request_sizes is the
    run's; Impl::plan_sizes the plan's. Symbols are grid sides so Cosmos's patch view and unpatchify need no
    divisibility proof (latent = 2·grid).
  * Templated: the DiT (base, hires) without inpaint conditioning and not regional; the VAE decode without
    the inpaint paste; hires encode; hires latent; init latent from noise. Exact tier: init latent from a
    picture, inpaint encode, enhance encode and source, regional (exact_only in the sampler's regional branch
    and the cross-attention).
  * The denoise replay walks every step (forward_count is the replay's own; steps keyed): no finish scaling.
  * component_drafts returns drafts into the caller's deque (each tile candidate its own scope, loads
    paused); component_plans keeps its signature for training (exact tier: the drafts' plans).
  * The Anima text stage stays on diffusion_text_resource_plans (ResourceLiveness, exact): out of this item.
- DONE (12-16) Anima templated (the 12-16 Anima design): AnimaStageSizes and request_sizes; latent_size,
  hires_size (also the decomposer's: one formula) and decode_pastes_inpaint as one definition each; the stages
  read sizes(req) (init latent from noise, the sampler's per-prompt narrows, hires latent); the source-picture,
  inpaint-paste and regional paths call exact_only; run_dit_sampler lost its unused act sizes; load and plan
  bookkeeping read weights through the weight readers (fb::weight_dense added for the buffers' density test).
  component_drafts returns drafts (each candidate's plan in the caller's deque, the component builds paused);
  component_plans keeps training's signature. The family planner's ImageTemplate is the one template routine:
  moss_template and anima_template give each op's sizes, its inputs' shapes, its counts and its VAE tile list; the shared code checks the shapes against the real inputs, declares the symbols, keys
  the rest and makes the trace's Meta inputs. key_anima_text leaves the lengths out for a template.
  Duplication found and converted (every site): the VAE tile batch limit (SDXL decomposer, SDXL training,
  MOSS, Anima) is vae_tile_batch_limit, its per-card part card_vae_tile_batch (keyed); the MOSS and Anima tile
  candidates are vae_tile_ladder (SDXL's ladder is a different algorithm). MOSS and Anima now take the
  card's lane setting (eff_vae_tile_batch) for their default batch, as SDXL always did.
- DONE (12-16) MOSS audit fixes (77e76b03): run_sampler declares its sizes (a build break). An operator use
  belongs to EVERY draft traced into its plan (ProgramUse::drafts; the store writes the list): the streamed
  depths copy one draft, and only the last copy used to get the use, so the template failed ("holds library
  operators planned without an operator use") for every always-stream key. Every ImageTemplate size is a symbol
  (none a key count): an op that never reads a prompt's length or the other pass's sides shares one template
  across them (a never-read symbol constrains nothing). Duplication converted (every site):
  inpaint_only_masked (inpaint_common) is the one "only masked" test (SDXL preparation, the Anima image
  preparation, both families' decodes and planners, the decomposer); hires_ratio_size(req, grid) the one hires
  formula (SDXL's five sites at 64, Anima and MOSS at 16; MOSS still honours a client's exact target first); the
  decomposer's image-preparation sizes are the families' own (request_sizes, latent_size); the real-token
  range is checked once (Gemma's encode_all_hidden, plain and unguarded; the LTX caller's copy removed); the
  Qwen3.5 count check is plain.
- DESIGN (12-16) upscaler and the standalone models templated (§11 table: SDXL upscale; tagger; embedders).
  The design includes searching every bit of code for duplication and correcting it.
  - shared_model_plans is the one planner of the standalone models (upscaler, tagger, background remover,
    vision and text embedders). Its sizes become ModelPlanSize{name, value, modulus}: modulus 0 a key count,
    else a PlanRequest::size symbol whose residue mod `modulus` is fixed (the guards on `% unshuffle`); the
    request is templated when any size is a symbol. The builder is handed the sizes as Dims (symbols or
    constants, in order) and a deque its plans live in until plan_stage returns, and returns drafts (an exact
    caller wraps its plans in plan::drafts_of). Its component work (shape modules, weight measurement) runs
    under PlanTracePause.
  - The RRDB tiled forward is the plan's replay (two copies before: the planner wrote its own replay of
    rrdbnet_tiled_forward). rrdb_tile_grid on Dims: an RRDB axis is a TileAxis over the reflect-padded picture
    (extent count*core + 2*margin, tile core + 2*margin, stride core: the last tile's start extent - tile is
    then (count - 1) * core, the TileAxis rule), so the groups are fb::plan_tile_groups; the group is
    fb::empty plus narrow copies (was a cat of the slices: the same one buffer). RRDBNet::forward on Dims
    (pixel unshuffle by fb::view, the unshuffle pad by plan::mod and fb::pad replicate, the 2x nearest
    upsamples by fb::interpolate to twice the size, the crop by fb::narrow). Forwards counted by
    fb::count_forwards.
  - The upscaler's sizes: height and width symbols (modulus the unshuffle factor), batch a key count. Its
    tile candidates (tile_ladder's fixed rungs, or the override; E6) and each candidate's tile-batch halvings are
    structure: keyed as lists, computed from the request's sizes outside the trace.
- DONE (12-16) upscaler templated (the DESIGN entry above, acc62941 and f9b25151): ModelPlanSize and
  ModelPlanBuilder; the four exact standalone builders wrap their plans in drafts_of; the upscaler's plan is
  rrdbnet_tiled_forward itself under each alternative's scopes (its own replay deleted), then the clamp, the
  flag and the encoder's copy as before; plan.forward_count starts at 0 (count_forwards adds the forward's).
  The weight and loader reads go through the weight readers; realesrgan.cpp and upscaler_cache.cpp are S1
  files. Also converted: MOSS latent_extent is one public rule (the decomposer's two copies and the warm
  check's).
- DONE (12-16) Anima audit fixes (1149bea2, 4f5a73ab): the Anima pixel-ceiling probe calls the drafts'
  resource_plans (a build break: only the MOSS probe had been converted). Duplication converted (every site):
  AnimaPipeline::latent_size(width, height) is the one even-latent rule (the init latent's noise plan, the
  probe's latent, the decomposer's image preparation); plan::prefix_sum is the packed-prompt offset of both
  families' sizes; the last SDXL training tile-batch copy (the VAE decode stage) is vae_tile_batch_limit; MOSS's
  smallest tile is min_vae_tile(bool) as Anima's. The Anima init latent from noise never reaches the family
  planner (the decomposer's noise plan): its template branch removed. The fused check counts an activation
  with fb::numel, not a weight reader.
- DESIGN (12-16) the hand-written plans on PlanTrace (§5.3 "thin uses"; the tagger's template, then the text
  embedder's and the text stages'). The design includes searching every bit of code for duplication and
  correcting it. Found: the tagger's plan (TaggerTrace) is ResourceLiveness, not a Meta trace, and prepares
  its attention and reduction operators directly (prepare_attention, fp32_reduction_workspace,
  trace_reduction_storage): a PlanTrace sees none of it, so a template of it cannot exist (no allocation is
  recorded, and PlanVariant::compile refuses a draft holding operators no use made). The parts:
  - PlanTrace records an allocation a hand-written plan makes (detail::on_planned_allocate: its aligned bytes
    as a Dim, explained by construction, in the body of the simulation that counts it) and its free (the
    existing on_meta_free). note_workspace takes an allocation id as well as a tensor (one body for both).
  - ResourceLiveness: Value shapes are plan::Shape; each simulation is a trace body (its serial from the one
    counter MetaAllocationTraceScope numbers with), every tensor recorded with its Dim bytes; finish(draft,
    output) writes the output, pool and activation as expressions (the Peak and Pool atoms of its body) when a
    trace records, else numbers (the one finish, as fb::finish_trace's). Its workspaces(use) makes a library
    operator's workspaces as simulated tensors noted as the open use's.
  - A hand-written plan's library operators are operator uses: plan::OperatorUseScope (under a
    MetaOperatorPlanningScope the plan opens for its card and plan), the workspaces from the simulation. The
    tagger's attention ("attention", attention_use_geometry's layout) and its RMS reduction ("reduction") go
    through it, replacing prepare_attention and the reduction helpers' direct calls there.
  - The tagger's sizes: the token grid's rows and columns (symbols; only the position embedding's resize
    reads them); the sequence length, the architecture and the layout are constants of the key. The seat
    sizing evaluates the one template per grid (tagger_seat_budget) instead of tracing about 5,000 grids.
- DONE (12-16) the vision embedder templated (§11 table, Embedder): encode_image on Dims (the patch count
  fb::dim, the grid's sides VisionInput Dims, the views, the reshape and the pooling's view by fb::view /
  fb::reshape and plan::floordiv); the grid check plain and unguarded; plan_vision_encode returns its draft
  (its plan in shared_model_plans' deque); the sides are symbols with modulus 3 (whole 3x3 blocks); the tower's
  weight measurement under PlanTracePause and its check a plain exception. (gemma4_vision.cpp is not an S1
  file: its host preprocessing reads picture sizes on purpose.)
- DONE (12-16) upscaler audit fixes: PlanRequest::size keys a symbol's residue mod its modulus (every family:
  a variant serves one residue, so sizes of another residue were a new variant, and a ninth discarded the
  template with an error); the upscaler keys each candidate's grid structure (tiled, each axis single), which
  the forward's guards decide, so one key is one variant; shared_model_plans is templated only when a symbol
  was declared (a size of 0 or 1 is a key count); the RRDB group buffer is freed before the forward (as the cat
  temporary was); the unused rrdbnet_tiled_forward(int, int) overload removed.
- DONE (12-16) vision-embedder audit fixes: aten::index ruled (one integer index on the first dimension:
  index.shape + self's other sizes; a boolean or broadcast index stays unruled) — without it the embedder's
  template never formed (the position-row gather); the tower is built inside the trace pause and the allocator
  pause (as MOSS, Anima, the upscaler); the RRDB grid compares both sides (a short-circuit recorded different
  guards for one structure) and keys whether each single axis has its full margin (the extent's residue, so the
  net's pad guards, follow it, for unshuffle 4); `stacked` released after the forward; one vision_patch_grid
  and one check_vision_grid for the five grid derivations and three block checks. Old store entries keyed
  without the residue are orphaned, never misread (their digest differs).
- DONE (12-16) RRDB audit round 3: the tall and wide comparisons keyed (bits 32, 64: both are recorded, and
  their OR alone left two outcomes under one key); the builder reads `tiled` from the keyed structure (a second
  rrdb_tile_grid in the trace recorded the same guards at another site). Verified, not changed: the last tile
  group's cell loop runs its traced length's count of narrow + in-place copy_ passes, which allocate nothing,
  so the recorded allocations follow the group's length formula alone (plan_chunks), as tiled_vae's do.
- DONE (12-16) the hand-written plans on PlanTrace (the DESIGN entry above), every hand planner converted:
  - PlanTrace: detail::on_planned_allocate records a simulation's tensor (its aligned bytes' formula, explained
    by construction, in the simulation's own body; frees by the existing on_meta_free); note_workspace by
    allocation id. MetaAllocationTraceScope::new_serial is the one serial counter both number bodies with.
  - ResourceLiveness: plan::Shape values; every tensor recorded; workspaces(bytes) holds a library operator's
    workspaces as the open use's (and charges library_workspace_bytes as MetaOperatorPlanningScope::workspaces
    does); ONE finish (fb::finish_simulation and finish_trace share finish_body: activation = peak - output -
    library, the library from the plan's uses in a template) for drafts and, via a draft, exact plans.
    Accounting change (deliberate, the Meta path's): a hand plan's library workspace is now held in its
    simulation and subtracted once, where before it was never simulated.
  - simulated_attention (attention_plan.cpp), simulated_reduction (reduction_plan.cu: the kernel's steps walked
    on paused Meta descriptors, each step's buffers held then freed, as replay_meta_storage),
    simulated_convolution (meta_operator_plan.cpp, convolution_meta_impl's use) — the one way a hand plan
    reaches a library operator; trace_reduction_storage removed (its last callers converted); work counted by
    fb::count_work (a "work" use: a formula in a template) where plan.compute_operations was added by hand.
  - Converted: qwen3 text (TextTrace), SDXL CLIP (ClipStorageTrace; its attention now funds the normalising
    copies the native plan reserves — before, normalize_inputs=false left a non-contiguous run unfunded: it
    threw), the tagger (templated: the grid's sides symbols with modulus 1; a side of 1 a key count). The
    unused plan_sage_attention removed. The SDXL tiled-attention dominance probe (sdxl_resource_plan.cpp)
    stays a direct prepare_attention: it compares, it plans nothing.
  - PlanRequest::memoize (shared_model_plans' last argument): false for the tagger seat's sweep, which now
    evaluates each grid from its key's template (a template's answer may exceed a trace's by up to 32 MiB:
    a seat sized from traces could be short of the plans jobs get). Its cost (about 5,000 evaluations) is to
    be measured on glucose; the old sweep traced them in about 640 ms.
- DONE (12-16) the text embedder templated (§11 table, Embedder): batch and tokens symbols (modulus 1; a size
  of 1 a key count); plan_qwen3_text_forward takes Dims (the diffusion text stages pass plain sizes: their
  exact tier is unchanged); the output and the INT8 linears' extra are formulas (the extra added to the
  draft's activation expression); the weights measured under PlanTracePause; its check a plain exception.
- DECIDED (12-16) the diffusion text stages (image_family_resource_plan.cpp text_plans: Flux2, Z-Image,
  Anima) stay on the exact tier, now on the hand-written port (operator uses, counted work, one finish): their
  alternatives include query-tiled attention, whose Math backend is planned with plain sizes
  (check_templatable: exact-only; SUPERSEDED by B15, 673b6ed3: the Math loop is on Dims and check_templatable
  is gone), and which alternatives exist is decided from the untiled plan's numbers (a
  tiled alternative is kept only when its workspace is smaller). A template of it would be discarded on its
  first trace. The SDXL CLIP plan stays exact for the same reason as before: every chunk is 77 tokens, so its
  key already names every size (no symbol to declare).
- DONE (12-16) hand-planner audit fixes:
  - HIGH: simulated_attention held the native operator's other buffers (input copies, log-sum-exp, the
    backend's) as numbers: constants in a template, so the text embedder's template stayed at the traced
    tokens' sizes (under a full trace at other sizes). Now the "attention" use's entry 2 (a hand plan's): its
    workspaces are the native's whole storage in its order, each a Workspace atom re-prepared at the evaluated
    geometry; the library is their sum (the native's workspace_bytes, as the hand plans funded it before).
  - Entry 2 counts the Math backend's kernels (the casts, GQA expansions and mask bias before the loop; per
    tile matmul, scale, softmax, nan_to_num, matmul, copy, the bias add, the causal arange/compare/fill; the
    causal columns' arange): the simulation never executes them. Entries 0/1 keep 1 (the Meta path runs the
    loop on Meta tensors; a Math use was exact-only then, check_templatable, removed by B15). The order of the storage
    within simulated_attention is not modelled (all of it is live at the call's end); the input copies stay
    funded for dense operands (the run may match the plan with strided inputs, which execute copies).
  - simulated_reduction replays the walk's lifetimes (each step's buffers made and released when the walk
    releases them: an accumulator spans the sub-iterators' steps), as replay_meta_storage holds them.
  - One use-geometry builder per kind, called by the Meta path and the simulation: attention_use_geometry_of
    (layouts), reduction_geometry_of, convolution_use_of (geometry and flags); simulated_convolution checks its
    channels and a non-empty output; workspaces() checks its extents.
  - Not changed, with reasons: the seat sweep's periodic checks and R3 verifications run inside it (each a
    tagger trace, cheap; to be measured on glucose with the sweep); TextTrace, ClipStorageTrace and TaggerTrace
    keep their own linear/norm/rms (each mirrors a different module's forward, whose kernels and counts
    differ); the text embedder's output is the requested aligned bytes (a formula), not the best-fit slot it
    was charged (output + activation still sum to the same peak).
- 12-16 glucose testset 1 (first build): (a) LTX's plan trace/finish lambdas captured their op block's locals
  by reference while plan_stage ran after the block: dead stack (garbage input shapes, one SIGSEGV in
  dims_of). Rule: plan_stage runs inside the block that owns everything its lambdas capture (swept: only LTX
  broke it). (b) R2 failed Anima's DiT: ATen's arange/linspace make `empty({0})` and resize it in their
  out-variant; the zero-byte allocation is freed inside the operator and is no output. A zero-byte
  allocation freed inside its operator is explained as constant 0 (explain_zero, shared with note_workspace).
  (c) The tagger seat sweep verified every grid on the first boot (ascending grids leave R3's verified range
  each time: 2168 x 0.7 ms = 2.0 s); persisted, the next boot evaluates. Its per-grid lines are debug now.
- 12-16 testset 2 (build after testset 1's fixes), found while it ran:
  (a) audit: "0 bytes and freed" was wider than the arange case (a symbol-derived size that is 0 at the trace
  would be a constant 0 in the template, and R3 never verifies a crossing of 0). Now structural: resize_meta
  calls plan::detail::on_meta_storage_replaced when it replaces an EMPTY storage; only that allocation is
  explained as constant 0. Any other unexplained allocation, zero-byte or not, still fails R2.
  (b) H3 DiT plan threw "NVFP4 metadata hardware query requires a native planning scope": its load moved
  ahead of the forward's MetaOperatorPlanningScope. The load gets a scope over a dropped plan of its own (its
  operators stay out of the forward's plan, as the comment there intends). LTX loads inside its scope: fine.
  (c) R2 "allocation (512 bytes) made by aten::empty is no output's storage" on H3 text, LTX connect and DiT,
  Anima DiT: pow.Scalar's Meta kernel makes the wrapped one-element scalar CUDA makes (RoPE frequencies:
  pow(theta, x)). Explained as an internal constant (explain_internal), as convolution's copies are.
  (d) SDXL VAE decode "two integer arguments with the value of one stashed size": narrow's start equal to its
  length (tile offsets) or dim. Stashes now carry an optional argument position; fb::narrow/slice stash their
  bounds at 2 and 3 and the rule reads only those.
  (e) OPEN: SDXL VAE decode tile=0 at 1024x680, verification: workspace_reuse_bytes template 1343572992,
  trace 1854753792 (R4 discarded it; jobs got the trace). The pool replay's event sequence differs at the
  larger size: suspect the attention use's backend/query tile choice (a native decision not guarded in the
  template; the Meta path's entry 0 records the traced backend's own tensors). To investigate on glucose.
  (f) traced_plan pointers of H3 and SDXL CLIP drafts pointed at lambda locals compared after the trace
  returned: their plans now live in a deque until plan_stage returns.
- 12-16 audit of the testset-2 fixes: the Meta kernels' own temporaries are explained by their layouts through
  one helper (explain_scratch, meta_operator_plan.cpp): group norm's fp32 accumulators [N, groups] and affine
  scratch [N, C] (every fp16/bf16 GroupNorm failed R2: the VAEs, the SDXL UNet), layer norm's and reflection
  pad's contiguous copies, complex abs's intermediate, pow's scalar. explain_internal does nothing while the
  trace is paused. A positional stash with a second entry for its argument fails the rule (a stale stash
  never silently wins). KNOWN LIMIT (unchanged): a template traced where a resized-from-empty size is 0 (an
  arange of a symbol at 0) lacks the replacement allocation; S3 keeps 0 and 1 out of the symbols, so only a
  derived expression at 0 reaches it, and R4 sees the nonzero-count difference whenever it verifies.
- 12-16 testset 3 (so far): (a) R1 on out-variants (H3 DiT/VAE and LTX RoPE: torch::mul_out into slices of a
  destination; RecordFunction names mul.out "aten::mul"): the elementwise and reduction rules gave a fresh
  dense result. out_alias: an output that IS one of the inputs is that input's layout (guarded to fit; a
  resized out argument is unsupported). (b) R1 on empty_like at constant size-1 dims (Anima): the stride of a
  constant size-1 dim is never stepped; R1 takes LibTorch's there. Symbolic sizes stay strict. (c) OPEN: H3
  VAE decode R2 "allocation (7 MiB) made by aten::bmm is no output's storage": a composite's inner bmm result
  freed inside it (matmul/linear on a non-contiguous operand). The R2 message now names the outermost
  operator too.
- 12-16 testset 3 result: 12 ok, 5 error, 6 interrupted (stopped early). ROOT CAUSE of every failure: a
  recording trace ran EVERY pass of a repeat (§5.2a says "the body is traced once"; only the exact path
  skipped settled passes). The SDXL VAE decode's tile ladder goes down to tile=1: on an 80x96 latent that's
  thousands of tile groups, each run through the decoder. One candidate cost 11-46 s, one stage's build
  150 s (prod's exact path: 0.3-0.6 s for the whole build). The plan workers were busy for minutes, so
  other jobs' stages were never placed: the stall watchdog (Anima, 300 s with no stage started) and
  client timeouts. FIX: plan_repeat is one loop with one settle rule for both paths. A recording trace
  skips the middle once two passes in a row leave the Meta pool unchanged (settling by pass 5, within the
  compiler's 4 head passes) and keeps the last 4 passes (the compiler's largest tail), which is stricter
  than the exact path's 1. The skipped passes are recorded (RepeatRecord::skipped; per plan, the skipped
  uses' invocations and compute; skipped nonzero allocations). The scope's compute, invocations and
  forwards are extrapolated as on the exact path. The compiler sets traced_count to the real count and
  adds each draft's skipped use work to traced_use_* (else evaluation counts it twice). A skipped repeat
  that doesn't compile to one middle is unsupported. template_trace adds the skipped nonzero allocations.
  The new variant's self-check and R4 still compare the template against this trace. Limitation: a
  count_forwards inside a skipped body would leave its symbolic sum short (none exist; every
  count_forwards sits outside its repeat).
- AUDIT of fe398c1f + a56eafcd: no critical or high findings. Fixed:
  - (M) The template check is no longer independent of the shortened trace. Edge passes more than four
    from the end would be folded into the middle unseen. plan_repeat now takes keep_last (at least 4), and
    plan_tile_groups keeps its last row plus one group.
  - (L) The tiers skipped differently. Now one rule: two settled passes and the same tail, exact or traced.
    Only a trace limits settling to pass 5.
  - (L) traced_nonzero_ now includes the skipped allocations.
  - (L) The R1 size-1 override wrote LibTorch's number into the layout, a constant where LibTorch's may
    follow the sizes. R1 now skips constant size-1 dims in the comparison and the rule's formula stays.
  KEPT: bound_free's "middle frees head at distance >= recorded middle" pin. With skips the recorded middle
  is short, so some loops pin and their key goes exact. That is the safe answer, because the skipped
  passes' frees cannot be checked.
- 12-16 18:36 FIXED (both faults, below): glucose's SIGTERM hung for the full 600 s stop timeout. SchedulerDriver::stop joined
  the tick thread, which was inside Scheduler::place -> score_and_pick -> Stage::resource_plans_for_inputs
  -> upscaler_resource_plans -> rrdbnet_tiled_forward, a template trace running every tile group (the old
  binary, before a56eafcd). Two faults: (1) fixed by a56eafcd (traces skip settled passes); (2) FIXED:
  placement asked every lane for plans (score_and_pick's refusal pass and structural test), including
  lane 0, which `ask` had skipped because it held another job's whole-job reservation. That ran the trace
  on the scheduler thread. From 18:05 to the SIGTERM there was not one placement, and the prod bot was
  connected. Scheduler::place now takes plans_ready, and the driver passes plan_built for the pooled
  stage: a card the workers didn't build offers no plans ("not plannable yet"). Composites made at
  placement still replay there, as no worker plans them.
- AUDIT of 96db5e10 + 851ce4c9: no critical or high findings. Fixed:
  - (M) Composites still traced on the scheduler thread on cards no worker built. A composite now
    places only on cards where every member's plan was built (PlacementPlans::ready).
  - (M) plan_built is no cache-hit guarantee (a key can move after the build). Placement now reads plans
    under PlanNoTraceScope: plan_stage answers from a memo or an applicable template, defers
    verification to a worker, and throws PlanNotBuilt instead of tracing. The card then offers no plans
    and SchedulerDriver::rebuild_plan asks it again (build.again), logged as [placement] ... rebuilt.
  - (M) The R1 size-1 change is reverted to taking LibTorch's stride into the layout: operator
    geometries (convolution, attention, reduction, LTX graph keys) read layout strides and must see the
    real tensor's. A pinned constant costs only a guard or a refused template.
  - (N) Removed the unused Scheduler::place_on.
  ACCEPTED, recorded here:
  - (M) A card the workers passed over (another job's reservation) offers no plans, so it reads as "not
    plannable yet". "Won't fit" and the reroute wait until it frees and is asked. Temporary.
  - (L) ask and placement can disagree about a card within one tick (a reservation released in
    between): one extra pass.
  - (L) keep_last can be longer than the compiler's tail limit of 4. If a long tail tokenizes
    differently, the compile throws and the key goes exact (loud, safe).
  - (N) The exact path now runs 2 settled passes plus a tail of 4 or more (cost only).
- 12-16 testset 4 (a56eafcd, first 100 jobs all ok): slowest plan build 9.6 s (was 150 s). 12 SDXL VAE
  templates discarded: "nonzero allocations: template X, trace X+496" (and once the reverse). ROOT CAUSE,
  pre-existing: sdxl_vae_resource_plans built its Meta VAE module lazily inside the first traced
  candidate's trace lambda, so that trace alone recorded the module's construction allocations. Which
  candidate traces first depends on memo hits, so two traces of one key differed by that constant block.
  FIX: model_shape builds under PlanTracePause + MetaAllocationTracePause (the convention every other
  family's model build follows: upscaler, LTX, H3, Anima, embedder). To check next run: does the OPEN SDXL
  VAE tile=0 workspace_reuse_bytes mismatch share this cause?
- AUDIT of fa08bf92 + 623e9955: no critical findings. 623e9955 verified correct. "Placement never traces"
  was not yet true. One cause underneath most findings: placement asked the plan cache again when the
  worker already had the answer. REDESIGN (fixes every in-scope finding):
  - Stage::resource_plans_for_inputs keeps what a plan worker built (built_plans_, per card,
    resource_plans' raw answer). Under PlanNoTraceScope a cache miss falls back to it. This fixes the HIGH
    (an unshared key never remembered, so a rebuild loop and a stage that never placed), key drift and
    memoize=false.
  - Templated tier under the scope: the memo only, so no variant evaluation on the scheduler thread and no
    unverified answer.
  - try_claim_stage and the video drain check read under the scope (a miss refuses the claim, or leaves
    nothing to test).
  - Composites read under the scope too. A miss queues a detached build (build_detached: a PlanTask with
    `detached`, deduplicated per op and card, no PlanBuild) on the plan workers, and the cohort narrows
    meanwhile. start_plan_worker_locked is the one worker start, used by start_plan_builds for both.
  - rebuild_plan is capped: after kPlanReplayAttempts the card is given up for the stage (PlanBuild::rebuilds).
  - R1 at constant size-1 dims takes LibTorch's stride only where the rule's differs; where it agrees the
    rule's formula stays.
  OUT OF SCOPE (recorded): claim_tag_stage plans on the scheduler thread. Tag stages are placed outside
  the plan workers, and their plans are the tagger seat's.
- AUDIT of 64ae3d25 + 6c2e6b0f: 2 HIGH, 4 MEDIUM, 6 LOW. No deadlock, no lock-order fault, no worker started
  off the tick thread. Testset 5 (623e9955) PASSED 278/278.
  - HIGH: built_plans_ (a whole stage answer) masked moved keys. Once built, any miss was served the old answer,
    so a key that moved (placeable_vram, card_vae_tile_batch, tagger seat) never rebuilt.
    REDESIGN: PlanBook. A worker's build records every plan_stage answer by its memo key (in finished(),
    before the request's finish; memo_key_of is now the one memo-key function). The Stage keeps one book per
    card (plan_books_, shared_ptr, replaced per build; an ahead replay adds to the current book). Under the
    scope, resource_plans runs in full and every key comes from the memo or else the book, only for that
    exact key. A moved key is in neither, so it throws and is rebuilt. Unshared keys ("every job traces its
    own") are answered from the stage's own book, which is that job's own trace. This also resolves the
    ahead-replay finding (only unchanged keys answer from it) and the empty-answer finding (resource_plans
    re-runs; nothing whole is cached).
  - HIGH: detached builds had no liveness checks. Now: the card must be online and every member Ready with a
    non-terminal owner, else no build; catch(...) added; detached builds on offline cards are written off in
    start_plan_builds like replays.
  - MEDIUM (composite loop and coarse key): the key is now op@cuda x width. The driver keeps composite_books_
    per key, adopted by each new composite, so unshared and evicted composite keys read from the book.
    composite_misses_ caps consecutive builds without a read at kPlanReplayAttempts; then the cohort narrows.
  - PlacementPlans::read: a whole scoped read calls it. Stages: read_plan clears rebuilds[cuda], so the
    rebuild cap counts misses in a row, not over the stage's life. Composites: read_detached clears the
    miss count.
  - LOW, destruction under the lock: replaced books are let go after the lock (Stage and driver).
  - ACCEPTED, recorded: (a) the templated tier is memo- or book-only under the scope, so a new size waits
    for a worker build; that is the cost of never tracing on the placing thread. (b) Books hold operator plans
    as the memo does; the memo is not cleared on card reset either. They die with the Stage, or are replaced
    per composite key, a finite set. (c) claim_tag_stage stays unscoped (tag stages are outside the plan
    workers).
- AUDIT of f9fafb04: 1 HIGH, 2 MEDIUM, 2 LOW, 2 NIT. Verified correct: book answers exclude host owners;
  finish is re-applied on each read; recording scope; lock order; no dangling thread-locals; ahead merge is
  bounded per Stage. Testset 6 (6c2e6b0f) PASSED 278/278. FIXES:
  - HIGH: the book skipped the cache's invalidation (a template discarded by R4 bumps its generation; unshare;
    the exact tier needing traced answers). PlanBook::Answer now records the template generation (0 for the
    exact tier) and whether the key was unshared. unbuilt() reads an answer only if the generation is still
    current and the unshared state matches; otherwise PlanNotBuilt and a rebuild.
  - MEDIUM, permanent composite lockout: the build count now rises only after a build ran or threw, not when
    one is queued or skipped as unwanted. Every job end (JobDone, Failed, Cancelled) clears composite_misses_,
    so a given-up composite is tried again once the work changes.
  - MEDIUM, claim-time narrowing never adopted the book: adopt_composite_books is now the one helper, used by
    the placement block and by the narrowing claim loop.
  - LOW: detached_builds_ entries carry the task id; a written-off build erases only its own entry.
  - LOW: composite books keep no unshared answers (those are their own cohort's trace).
  - NIT: adopt_plan_book lets the replaced book go after the lock.
- AUDIT of 6202e062: 1 HIGH, 1 MEDIUM, 2 LOW, 1 NIT. The event-bus threading, stop() teardown, task-id erase,
  adopt helper and lock order were verified correct. FIXES:
  - HIGH: a discard sets exact_only together with the generation bump, so the key reaches the exact branch,
    which passed no generation; a discarded template's untraced answer was still read. PlanBook::Answer.traced:
    the exact branch now reads only generation 0 or traced answers (the memo's own rule); the templated branch
    still compares generations. AnswerKind is the one description finished() records.
  - MEDIUM: a composite with an unshared key is never readable (composite books drop unshared answers).
    composite_unshared_ (permanent, as unsharing is) stops its builds; the cohort narrows.
  - LOW: a job end took the whole cap away. Now each job end takes one off every count, so a given-up
    composite gets at most one build per job end and still recovers.
  - LOW: an exact-tier check mismatch records its fresh answer as unshared (no wasted rebuild).
  - NIT: stage.hpp includes <utility> for std::exchange.
- AUDIT of adb28b1c: no CRITICAL or HIGH (the 6202e062 HIGH is verified fixed); 2 MEDIUM, 2 LOW. FIXES:
  - MEDIUM: composite_unshared_ (op@cuda x width) was far coarser than a memo key: one cohort at one size
    killed that width's batching on that card for the process. Removed. PlanNotBuilt now says whether the
    missing key is unshared (unbuilt() knows it). The composite's `missed` builds nothing only for that
    precise miss; the cohort narrows. PlacementPlans::missed now receives the PlanNotBuilt.
  - MEDIUM: a memo-served templated answer was recorded as untraced even when the memo's was a trace, so the
    book refused what the memo reads. Now it records memo->traced (and untraced for a variant's answer).
  - ACCEPTED LOW: while a composite stays given up, the warning repeats once per job end (bounded); job end
    also lowers counts below the limit, so a fast-moving key gets about one build per job end.
- 12-16 testsets 7 and 8 PASSED 278/278 (f9fafb04, adb28b1c). Composite cohorts are built off the placing
  thread (4 misses, then one 1.5 s detached build, then placed).
- REGRESSION, mine (a56eafcd): upscale plan builds took 17-31 s, with 2.06M allocations over 12 traces.
  plan_tile_groups kept its whole last row (columns/batch + 1 passes), and the upscale alternatives halve the
  tile down to 1 px (1024 columns at 1024 px), so the tiny tiles traced about 2,000 RRDB forwards. FIX:
  plan_tile_groups uses the standard tail of 4 again. Its documented contract (a group's allocations follow
  its length, never its positions) makes the last row's groups repeats of a middle one; both callers comply
  (ESRGAN copies by position only; the VAE's feathers are precomputed and its blend temporaries are
  out_h x out_w). The audit's concern (edge passes skipped unseen) applies only to a body that breaks the
  contract, which the header now forbids. OPEN QUESTION, not changed: whether the 1 px upscale alternatives
  should exist at all.
- DIAGNOSTIC (7daddc62): an R4 discard now names the first allocation where the template's replay and the
  fresh trace's variant differ, and where their pools part, each with its maker (ProgramSite::maker,
  diagnostic only, never stored). Pending its first reading for the SDXL VAE tile=0 pool mismatch.
- AUDITS of 7daddc62/d1560aa8/dd4e79a9 and 25a2916d: no defects above LOW. Both tiled callers verified to
  allocate by group length only. FIXED: the R4 block's catch(...) ends a due check; replays are skipped
  for a template already discarded; stored variants borrow the other side's maker; keep_last REMOVED from
  plan_repeat/plan_chunks (the tail is a constexpr 4). This supersedes the keep_last entries above (the
  a56eafcd audit's "(M) ... keep_last" and "(L) keep_last can be longer than 4"): no longer the API.
- 12-16 testset 10 (dd4e79a9): upscale plan builds 0.8-1.0 s (were 17-31 s), 67k allocations (were
  2.06M). FIRST DIAGNOSIS of the SDXL VAE tile=0 discards: the replays part at allocation 91, the output of
  aten::upsample_nearest2d. At 1024x680 the template gives 31,457,280 bytes and the trace 44,564,480
  (512 x 170 x 256 x 2: the latent height 85 doubled). The template's height term is wrong, as if the
  height were 60. At 640x1024 the template gives 52,101,120 and the trace 41,943,040. The diagnosis now
  prints both sides' formulas at the divergence (next reading).
- ROOT CAUSE, SDXL VAE tile=0 discards (8d38d78b): with formulas, the diagnosis showed the template's
  upsample_nearest2d output was a CONSTANT (31457280, the traced size's). torch interpolate with a
  scale_factor gives the trace an output size it can't link to the picture. Fixed with fb::interpolate
  and {2H, 2W} Dims, the existing convention; nearest 2x is identical. Converted every model-forward site
  of the pattern: SDXL VAE, Flux2 decoder upsample, Flux2 upsampled_rows, LTX TAE. The other raw interpolate
  calls are masks or preprocessing on request-constant sizes (not traced with symbols), or bicubic
  (sdxl_bicubic_to_target, keyed sizes).
  TARGETED TEST (owner 12-16: targeted tests, not the full set per fix): tools/testset/target_sdxl_vae.ini
  (12 sizes, 2 steps) PASSED 12/12 in 13 s, no discards: 237 vae_decode template+verify, 309 trace.
- AUDIT of 8d38d78b: nothing above LOW. Bit-identical: with explicit sizes the scale is float(H)/2H = 0.5,
  as with a scale factor of 2; the CPU path is dst>>1 either way. dtype, memory format and contiguity are
  unchanged; fb::interpolate and fb::dim work on real tensors outside a trace. LOW, checked and NOT a bug:
  the MOSS inpaint mask resizes (inpaint_common mask_feather, moss_pipeline bicubic) take request-constant
  sizes, and the stage is fb::exact_only ("a MOSS init latent from a source picture") just before them, so
  it is never templated. Not plan-traced: BiRefNet, training, and preprocessing resizes (would need the
  conversion if ever traced symbolically).
- (Moved to the TASK LIST as C1.)
- NEXT: every site of §0 onto plan_stage with a typed PlanKey (`generate_plan_signature` becomes PlanKey
  fields), in §11's order (H3, SDXL, LTX, MOSS/Anima, standalone models, training on the exact tier), each
  family's model code onto Dim as it moves; then §9 deletions.
Testing starts only when all code is written (owner).

## What the plan system is for
For one stage on one card, a plan lists the ways the stage can run (weights resident, streamed, tiled) and
what each costs: durable bytes, workspace bytes, H2D bytes, compute. The scheduler picks a card and a way from
those numbers, and the stage then runs exactly the way that was picked. Today each answer costs a full trace
of the model, 0.3-6 s, for nearly every job, on the placement path. This design makes the answer an
evaluation of formulas, with the bytes never under a full trace and at most 32 MiB over.

---

## 0. Duplication search (the design includes searching every bit of code for duplication and correcting it)

Every resource-plan site in src/ was read on 2026-12-16
(`grep -n "shared_resource_plans(\|cached_resource_plans(\|shared_model_plans("`), and the tracers, the Meta
kernels and the tiled loops beside them.

**Two caches doing one job.**
- The burrow-wide `ResourcePlanCache` (`shared_resource_plans`, `shared_model_plans`) has 11 sites (grep of
  2026-12-16):
  - sdxl_resource_plan.cpp:787 (denoise template), stage_decomposers.cpp:1245 (VAE template);
  - h3_resource_plan.cpp:292, ltx_resource_plan.cpp:365;
  - image_family_resource_plan.cpp:279 and :350 (Anima/MOSS, :350 only when the job has an owner);
  - bgremover_resource_plan.cpp:17, embedder_cache.cpp:162, text_embedder.cpp:417, tagger_cache.cpp:730,
    upscaler_cache.cpp:410.
- The per-attempt `Stage::resource_cache_` (`cached_resource_plans`), thrown away with the attempt, has 16 sites:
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

**Two tracers doing one job, each with its own copy of the simulation.**
- `MetaAllocationTraceScope` (lora.cpp:1165; its state at :58): runs the real model code on meta tensors and counts allocations at
  the Meta allocator. 17 files use it.
- `ResourceLiveness` (resource_liveness.hpp): shape arithmetic written by hand beside the model code. 7 files
  use it (SDXL CLIP, qwen3, Sage, MOSS, tagger, text embedder, image family text).
- The live/peak count and the best-fit graph-pool simulation exist twice (lora.cpp's Meta allocator,
  :100-165, and resource_liveness.hpp:54-60).

**Two "trace one tile group, skip the identical rest" mechanisms, and one loop with neither.**
- tiled_vae.cpp:149-181 and :368-397 (the `replay` skip in the SDXL-class tiled decode and encode).
- ltx_vae's `decode_tiled` has no such skip: its plan traces every tile of every candidate (§1).

**Three post-lookup "attach the owners" copies.**
- `shared_model_plans` (prepared models, retained components);
- diffusion_text_resource_plans (LoRA factors);
- the image family's host-owner attachment.

**The same `finish_trace` arithmetic** (output bytes, pool bytes, activation = peak − output − library) is
written in h3_resource_plan.cpp:85-92 and again in bgremover_resource_plan.cpp:45, anima_pipeline.cpp:1905,
gemma4_vision.cpp:629 and the other builders. image_family_resource_plan.cpp:204 is a variant that leaves out
the library term and the saturating guard; the one `finish_trace` takes the library term for every family,
which corrects that family's activation bytes (its library workspace is counted once, not twice).

**The upscaler's tile geometry is written twice:** upscaler_cache.cpp:440-443 (the plan) repeats
realesrgan.cpp:282-286 and :418 (execution). One function serves both (§9).

**One ad-hoc plan path outside any cache scheme:** `prewarm_h3_dit_resource_plan` (std::async in
H3TextEncodeStage::run).

All of the above become the components of section 5. Section 9 lists what is deleted.

---

## 1. What exists and what it costs (measured)

### What wrongly enters the keys

| Site | Wrongly in the key | What the plan actually reads |
|---|---|---|
| SDXL denoise (sdxl_denoise_template_key) | prompt text, negative prompt, CFG value, denoise strength, hires settings, steps | latent shape, encoded text shapes, UNet layout, sampler class, forward count |
| LTX, every op (ltx_resource_plans) | `generate_plan_signature` (model name, steps, CFG, sampler…), LoRA contents, every bundle source | that op's inputs and weights layout |
| Anima/MOSS, every op (:279/:350) | `generate_plan_signature` | the same |
| H3, LTX, MOSS, Anima | steps (the H3, LTX and image-family builders trace one forward and set `forward_count` from the steps) | — (the SDXL denoise builder, unlike them, traces every step: item 1 below; in this design steps are a loop count, §5.2a) |
| Every family | the card's index or UUID | the card model and workspace grant |

### Measured cost

Sucrose, old binary, last ~12 h of its log, 2026-12-16:

| Op | Builds | Total build time |
|---|---|---|
| H3 templates | 96,012 | 18,866 s |
| SDXL denoise_base | 101,576 | 9,133 s |
| LTX VAE decode | 1,329 × 5.8 s | 7,718 s |
| H3 VAE decode | 10,187 × 756 ms | 7,704 s |
| LTX DiT | 12,334 × 296 ms | 3,657 s |

Glucose's earlier runs: MOSS VAE decode built 3,503 times (2,329 s).

**Where a build's time goes** (Glucose log, `[ltx-vae-plan]` timestamps, 2026-12-15): the LTX VAE builder
traces every tile of every tiling candidate. A candidate with no tiles or large tiles takes 40-130 ms, and
that includes preparing every convolution of the VAE on first sight. A candidate with 1-latent tiles takes
2.3-3.7 s. Build time follows the number of operators traced. Preparing a whole model's library operators
costs at most ~0.1 s, once per geometry per process.

### How many code paths a plan takes (measured)
A formula set (§3) covers one code path, so the number of paths per op decides how the design must hold them.
- **Measured from Glucose's log, 2026-12-16:** SDXL-class VAE decode, 17 sizes, 6 different whole-plan
  structures (9, 11, 12, 13, 14 or 15 tiling candidates). LTX VAE decode, 6 shapes, 4 structures (1, 3, 4 or 20
  candidates). A plan's number of tiling candidates changes with the picture size.
- **The plan-paths test, run 2026-12-16 on Glucose** (tools/testset/plan_paths; 142 jobs, 25 models, every
  architecture and weight format on the burrow except those Glucose does not serve (Z-Image, the embedder;
  Q-G); 8 minutes; whole traces with every operator's shapes and every
  allocation, analysed by analyse.py, diff.py and converge.sh). (A first claim here, that replaying each
  trace's allocations gave its traced peak exactly, was checked with the frees numbered wrongly; the replay
  is now verified exact on every trace, peak and pool, by `prove.py qsim`: Q-A.)

  | Op | Shapes | Code paths |
  |---|---|---|
  | SDXL denoise | 8 sizes, 4 weight formats | **one** at every size and format |
  | Anima DiT | 7 | **one** |
  | Text encoders (SDXL, MOSS, LTX), LTX connect, H3 audio decode, MOSS init latent | 3-8 each | **one** each |
  | MOSS DiT | 8 | one for 6 sizes; 1536x1024 and 2048x2048 take a branch |
  | H3 DiT | 7 | 3 sizes share one; the rest differ by items 1 and 2 below |
  | LTX DiT | 5 | differ only by local branches (item 2) |
  | Tiled VAE decodes (SDXL, Anima, MOSS, LTX, H3) | 5-8 each | differ in the NUMBER of tiling candidates |

  What the splits are, read from the traces:
  1. **Loops whose count is a size or a setting.** The SDXL denoise plan traces EVERY sampling step (32,174
     events at 2 steps, 191,604 at 12, counting operator starts, allocations and frees), so today's plan cost grows with the step count. The H3 DiT runs its
     row-wise operations in 8,192-row chunks when the sequence is longer (`kH3RowChunk`; 536x536 does four
     `narrow`s of 8,192 rows, 416x512 none). Both are repeat loops (§5.2a).
  2. **Local branches that recur in every block.** Aligned with GNU diff, the LTX DiT at two sizes differs in
     1,728 short stretches (7% of 232,360 events): the commonest is a `zeros` padding buffer present at one
     size only (1,151 times), and five others occur 96 times each (once per block): the NVFP4 activation path
     pads the token rows when their count is not a multiple of the kernel's tile. One branch per code site,
     taken the same way in every block (§5.2a, branches keyed by site).
  3. **The number of alternatives** (tiling candidates) changes with the size (§5.2a: the list is computed by
     plain code per job, and each candidate is its own region).
  Checked further: the MOSS DiT's branch at 1536x1024 is 132 of 22,000 events in 6 short `narrow`/`slice`
  stretches (a chunked operation above a size: a loop count); the H3 DiT at 121 against 241 frames differs by
  the same two per-block patterns as item 2 plus the row chunks; the MOSS and LTX VAE candidates at two sizes
  differ only by repeated stretches that each begin with a tile or time-window cut (`narrow`), and the LTX
  trace doubles from 121 to 241 frames: tile and window loop counts, as §5.8 has them.
  **Every allocation is a formula of the sizes** (first look; Q-B has the full measurement). SDXL denoise,
  8 sizes, 5,223 allocations: 1,214 constant;
  3,881 are `K x product(level size^e)` with the latent's per-level sizes (`ceil(h/8/2^k)`); the other 128
  are all `align512(1.875 x roundup(h x w, 128))`, NVFP4's scale buffer with its rows padded to 128 (the same
  padding as item 2). All are in the expression language of §5.1 (floor division gives ceil and round-up).
  Settings: CFG 1 and a short negative prompt leave the SDXL denoise structure unchanged; longer prompts,
  BREAK and AND change it (more text chunks or conditionings: symbols and counts in the key).
- **What the design does with it:** every split found is one of the three kinds §5.2a holds inside one
  template (a loop count, a local branch, the alternatives list); none needs a second template.

### Prod traffic

Last 150k queue rows, finished jobs, read 2026-12-16.
- **Steps:** TXT2IMG has 31 distinct values (20/30/50/40 are 93%). Hires is always 15. Video is always 8.
- **Image sizes:** SDXL-class 211 distinct, MOSS 84, Anima 19. 1024×1024 and 640×768 are 60% of TXT2IMG.
- **Video:** H3 115 distinct sizes, LTX 115. Frames are 121/241/361/481 for over 99%.
- **H3 text tokens:** continuous, about 280-760 by a chars/4 estimate. Sizes × frames × tokens never repeat
  often enough for a cache keyed on exact shapes to serve the H3 DiT.

---

## 2. Research and measurements behind the design

### The science the design is built from
Numbers in brackets are the Sources list at the end of this file.

| Idea | Source | Where it is used here |
|---|---|---|
| Symbolic shapes: trace once with sizes as symbols; guards record shape-dependent decisions; other shapes are evaluated | PyTorch `ShapeEnv` / dynamic shapes [1]; TVM Relax, symbolic shapes and symbolic memory planning (2023) [2]; SoD2, covers Stable Diffusion (ASPLOS 2024) [3] | §3, §5.1-5.4 |
| Per-operator memory as symbolic expressions | BladeDISC++ (NeurIPS 2024 workshop) [4] | §5.4 |
| Concolic execution: run on real values while carrying symbolic expressions beside them, recording a path condition at each branch | DART (Godefroid, Klarlund, Sen, PLDI 2005) [5] | §3: the trace is concrete, the formulas ride beside it |
| 0/1 specialisation: sizes 0 and 1 are constants, symbols are assumed ≥ 2 | PyTorch dynamic shapes [1], [6] | §4 S3 |
| Value ranges and modular facts about symbols, used to prove a guard always true and drop it | PyTorch `ValueRanges` [1]; TVM `arith::Analyzer` (ConstIntBound, ModularSet) [7] | §5.1 |
| Translation validation: check each produced result against the source instead of proving the producer correct | Pnueli, Siegel, Singerman (TACAS 1998) [8] | §4 S5-S7 |
| Differential testing of each operator rule against the real library | standard compiler-testing practice (as in [8]) | §12 |
| Keep size-dependent loops and branches INSIDE the program; specialising and guarding "has to recompile whenever the size changes", and unrolled loops grow with the iteration count | PyTorch control-flow operators (`cond`, `while_loop`, `scan`) [9]; Tempo (2025: loop and if nodes with symbolic bounds) [10] | §5.2a |
| Split the program where shapes stop being predictable into regions analysed independently | SoD2 §4.3 [3] | §5.2a regions |
| Grow a branch's other side the first time it is taken, attached where the paths part | trace trees: Gal and Franz (2006) [11]; TraceMonkey (PLDI 2009) [12] | §5.2a arms |
| A fixed limit on specialised versions, then the slow correct path | PyTorch `recompile_limit` (8 per function, then uncompiled) [13]; polymorphic inline caches (Hölzle, Chambers, Ungar, ECOOP 1991) [14] | §5.6 |
| The peak comes from replaying the allocator over the trace, not from a closed formula | xMem (2025) [15] and VeritasEst (2025) [16]: allocator simulation over a recorded trace, 5-10% error; SoD2 §4.4.1 [3]: the memory plan is generated at run time once sizes are known | §5.4 evaluate |
| A shape-only run of a diffusion model predicts its memory, because operator order and tensor shapes are set by the architecture and the shape, not the prompt | Xema (2026) [17]: one shape-only execution per (model, H, W, frames) template, planned offline, kept in a plan table the serving runtime reads | §3. Xema confirms the premise; it plans each template separately and does not handle a shape it has not planned, which is the gap this design's formulas close |
| Estimators that do not replay the real code under-estimate | 2026 comparison of Horus (analytic), PyTorch FakeTensor and GPUMemNet (learned) [18]: FakeTensor "consistently underestimates" (P50 error 1.16 GB, P99 6.82 GB over 2,030 models) because it misses allocator reservations and intermediate buffers; learned estimators fail on unseen layers | §3: the design traces the engine's real code with its own Meta kernels and allocator hook, and replays the graph-pool simulation, rather than estimate from a model description |
| Static address planning can beat the caching allocator (58-89% utilisation on diffusion) | Xema [17] | not used: §10, static offset planning changes the arena's behaviour, which is outside this design |

Rejected by the owner, and absent from this design: buckets (vLLM, SGLang, NVIDIA CUDA Graph guidance) and
planning at an upper bound (Nimble [20], TensorRT profiles, ExecuTorch). Both reserve more than the job needs.

### Tiled decoding: nobody publishes a memory model, so the design has its own
Searched 2026-12-16 [19]: ComfyUI and diffusers set a fixed tile size by hand, ComfyUI-TiledDiffusion picks one from
a table by VRAM size, and others decode whole and tile after an out-of-memory error. None predicts the memory
of a tiled decode. The engine already does better (it traces the real tiled decode, candidate by candidate),
and §5.8 turns that into a model evaluated per job.

### Probe 1: LibTorch's own symbolic sizes do not work in C++ (measured)
A throwaway program (scratchpad, not in the repo) on our pinned LibTorch 2.13: a C++ `c10::SymNodeImpl`,
symbolic-sized meta tensors, 84 operator calls. **10 passed, 74 failed.** Failing, among others: add, mul,
silu, linear, matmul, reshape, flatten, cat, chunk, softmax, sum, mean, conv2d, pad, interpolate, embedding
and `size()` itself ("TensorIterator does not support symbolic shapes; please implement this operator in
torch/_refs", "PyTorch was compiled without Python support"). LibTorch's C++ kernels hand symbolic shapes to
Python. **c10's symbolic layer is not used anywhere in this design.**

### Probe 2: LibTorch's C++ operator observer works (measured)
`at::RecordFunction` thread-local callbacks (the profiler's hook, a supported C++ API) report every operator
the dispatcher runs on meta tensors, nested ones included, with inputs and outputs:
`linear` → `view`, `t` → `transpose` → `as_strided`, `addmm`, `view`. The observer only observes; LibTorch's
kernels keep computing every result.

### Read in LibTorch 2.13's headers
A run-time hook for size reads on ordinary tensors exists only through the Python interpreter slot
(`TensorImpl::matches_python_custom` asserts the Python dispatch key). It is not used. Size reads in our model
code are controlled at build time (§4 S1).

### Read in our code
- **The Meta allocator hook** (lora.cpp:100-165) returns a `DataPtr` whose context is its own `Allocation`
  object. A tensor's storage therefore identifies exactly which allocation backs it.
- **The engine installs its own Meta kernels** (meta_operator_plan.cpp:324-335: resize_, convolution,
  index_select, reflection_pad2d, flip, native_layer_norm, native_group_norm, relu, relu_, abs.out,
  pow.Scalar, nan_to_num.out) so a Meta trace allocates in the same order as CUDA, temporaries included.
- **Execution requires each operator's plan to match its exact geometry** (convolution_plan.cpp:844,
  attention_plan.cpp:533/:569, nvfp4_native.cpp:229).
- **Training plans replay complete optimizer steps** (forward, loss, backward, update) on Meta with autograd
  (train_stages.cpp:2976-3030).
- **A plan has a part that does not depend on the job's shape** (weights: resident bytes, streaming ring,
  layouts, from the model's layout) and a part that does (the forward trace: peak, pool, outputs).
  `modes()` (h3_resource_plan.cpp:109) derives the resident and streamed alternatives from both.

---

## 3. The mechanism

**Trace once per code path, with every size carrying its formula. Evaluate per job.**

1. **The trace stays a real, concrete trace.** The model code runs on ordinary meta tensors at the job's real
   shape, exactly as today. LibTorch's kernels, our Meta kernels, our managed operators and the Meta allocator
   work unchanged.
2. **A shadow layout rides beside each tensor:** its sizes, strides and offset as expressions in the job's
   symbols. The operator observer applies one **shape rule** per operator to carry the layout from inputs to
   outputs (§6).
3. **Every allocation gets a formula.** Each allocation the Meta allocator makes is tied, through the storage
   it backs, to a tensor with a shadow layout, and recorded as `align(elements × item size)` in expressions.
4. **Every shape-dependent decision becomes a guard:** a recorded condition on the symbols (§4).
5. **The result is a template:** the ordered allocations (formula sizes) and frees, the library operators'
   geometries (formulas), the plan's fields (formulas over the trace's results), and the guards.
6. **Per job:** bind the symbols, check the guards, evaluate the formulas, replay the live-bytes and
   graph-pool simulation on the evaluated sizes, fetch the library operators for the evaluated geometries.
   No model code runs.
7. **Loops and branches live inside the template** (§5.2a). A loop whose count depends on the shape is one
   body and a count formula. A decision that depends on the shape is a branch whose other side is added the
   first time a job takes it. One template per op therefore serves every shape; a new trace is needed only
   for a side of a branch no job has taken yet.

**There are no buckets.** Every job gets its own numbers. Steps, batch, tokens, frames and sizes are all
just symbols.

---

## 4. Soundness: how a wrong plan is kept from being used

A template is wrong in exactly two ways: a size that should be a formula was recorded as a constant, or a
decision that depends on a size was taken without a guard. S1-S4 stop both where they would arise. S5-S7
validate every template against real traces anyway. What remains after S7 is stated at its end: the checks
before use are strong, the periodic checks afterwards only detect.

**S1. Model code cannot read a size as a plain number without it being recorded.** ("Model code" means the
engine's C++ sources that implement the models, not the safetensors files, which this design never touches.)
- Traced code reads sizes only through `fb::dim` / `fb::shape` / `fb::numel` (they return `Dim`, which keeps
  the formula) or `fb::raw_size` (returns a plain number and records the guard "this size equals this value").
- **Enforced at build time** by an AST check (clang-query over compile_commands.json): in every engine source
  outside an explicit list of non-model files, a call of any size, stride or layout accessor fails the
  build: the `at::Tensor` and `TensorImpl` methods `size`, `sizes`, `sym_size`, `sym_sizes`, `numel`,
  `sym_numel`, `nbytes`, `dim`, `ndimension`, `stride`, `strides`, `sym_stride(s)`, `is_contiguous`,
  `storage_offset`, `sym_storage_offset`, `is_non_overlapping_and_dense`, `suggest_memory_format`, and the
  free functions `at::size`, `at::numel`, `at::stride`. LibTorch helpers that read sizes and strides inside
  (`at::native::cudnn_conv_suggest_memory_format`, called by convolution_plan.cpp:828 and
  meta_operator_plan.cpp:252) are called only through `fb::` wrappers that take the shadow layout. The files
  outside the check (weight loading, tools, the scheduler) are named in one CMake list. The accessor list is
  checked against LibTorch's TensorBody.h and TensorImpl.h at every LibTorch upgrade (§10). The matcher is typed, so `std::vector::size()` is untouched. It is a new
  CMake target (the existing bus.take tripwire, CMakeLists.txt:648-652, is a post-build shell script, the
  model for running it on every build), run wherever clang-query exists, which includes the dev host every
  commit is built on (/usr/bin/clang-query).
- Turning a `Dim` into a plain integer (`Dim::value()`), comparing two `Dim`s, or looping to a `Dim` records
  the guard at that moment.
- **`Dim::scalar()`** returns the number with no guard, for a size used only as an operator's scalar
  argument or a tensor's contents (coordinates, frequencies, scales). It returns a `ScalarValue` (a wrapped
  integer or double), not an integer: the shape-taking wrappers (§5.2) and `Dim` refuse it at compile time,
  and the AST check rejects unwrapping it into an integer that reaches a shape argument (`arange`, `narrow`,
  `repeat_interleave`, `topk`, `full`, `linspace` counts). Sound on Meta: contents do not exist, and a
  scalar argument never sets a shape. A misuse that slipped past both would not be caught by R1/R2 (they
  check at the trace's numbers) but by R3's second value (§4).

**S2. An operator given plain integers where its inputs are symbolic is handled soundly.** The rule treats the
integers as constants, and records as guards whatever equalities the shapes then require (in a `view`, the
element counts of input and target must be equal).

**S3. 0/1 specialisation.** A symbol is never bound to 0 or 1. A size that is 0 or 1 on a job is a constant,
and which sizes are constants is part of the key's structure. Every symbol carries the range guard `≥ 2`.
Broadcasting and squeezing then cannot change behaviour between two jobs of one template. (CORRECTED 12-18:
this sentence also named contiguity. That holds for a dense tensor of plain symbols only. A view over part
of its base, or a tensor with a derived size that can be 1, is contiguous at one binding and not at
another: S9.)

**S4. Decisions inside LibTorch that depend on size values are ported into the rules.** Whether a `reshape`
aliases or copies, how many pieces `chunk` returns: the rule decides on the shadow layout with the same
algorithm LibTorch uses and records each comparison as a guard. Whether `contiguous` copies is decided where
the copy is dispatched, and the facts it rests on are guarded where its result is used (S9: LibTorch takes
that decision before any operator runs, so a rule alone never sees the alias case). §6 classifies
every composite operator the engine calls as "own rule" or "transparent: its decomposition reads ranks and
dtypes only".

**S5. Every rule is checked on every trace (R1).** The rule's output layout, evaluated at the trace's numbers,
must equal the layout LibTorch actually produced. A mismatch is an error: no template is made.

**S6. Every allocation must be explained (R2).** Each allocation must be tied to a formula that evaluates to
exactly its bytes at the trace's numbers. An unexplained allocation means no template is made.

**S7. Every template is validated against full traces (R3, R4).**
- **R3.** A template is never used along a dimension it has not been verified along. Dimensions are not
  only symbols: branch conditions, divisions and counts are expressions over SEVERAL symbols (`rows mod 128`
  with rows = video + audio + text tokens), and a job can combine values each verified alone into a value
  of such an expression never seen. R3 therefore keeps two things per template, and per arm:
  - **The entries a job exhibits** (its verification signature, computed during evaluation; a symbol's value
    is NOT an entry, or the template would be an exact-shape cache):
    - for each branch condition of the arms the job takes, its outcome;
    - for each floor, ceiling or modulo sub-expression `e / d` or `e mod d` in the formulas the job evaluates,
      whether `e mod d` is 0 (the one fact that separates a floor from a ceiling: Q-C's SDXL 27 MiB lesson),
      and (12-18, C3) whether the variable part of `e` is a multiple of `d`: a ceiling division of W by d is
      built as floor((W + d - 1) / d), whose first fact asks whether W is 1 more than a multiple and never
      whether d divides W, the fact that changes a tiled program (`Signature::division_class`, four classes
      a node);
    - for each loop count and tile count, its class: 1, 2, 3 or 4-or-more (first, middle, before-last and
      last bodies coincide differently at 1, 2 and 3: Q-H, and H3's temporal chunks); with a middle, four or
      more passes of which none is a middle pass, and of which one is, are each a class of their own (E20:
      classes 9 and 10 of `count_class`; a loop the job does not reach, inside a middle the job has no pass
      of, is a class of its own, `kClassNotReached`, never "no pass");
    - for each symbol, whether its value lies inside the range of values already verified (a value below the
      smallest or above the largest verified one is an entry: the template is not trusted to extrapolate).
    The entries are bounded by the template's own expressions (one per condition, division node and count),
    so a signature has a fixed size per template, typically some hundreds of bits.
  - **Coverage per symbol:** a value already verified is covered; any other value is covered inside the
    verified range once the symbol has passed at `min(2, n)` distinct values, `n` being the number of values its
    bounds and modulus allow (E19, 12-18; it was `min(8, n)`, which prod's own step counts never fill). Two, not
    more: formulas are derived from the trace, not fitted, and the defect verification catches (a size the trace
    did not record, frozen at its traced value) disagrees at any second value. A value that is always the same is
    a constant of the key by S3's rule (prod video's 8 steps make `S` a key constant for video).
  A job is traced in full, and compared, before the template's answer is used, when it exhibits an entry not
  yet passed or its key's symbols lack coverage. Only otherwise does it skip the full trace; checks then
  become deferred and periodic (every 64th use, memo hits included).
  - **Verification is per arm.** An arm added by a job taking a new side (§5.2a) starts unverified: its
    first use beyond the job that created it is traced in full, and it carries its own entries and coverage,
    as a new template would.
  - The cost of R3 against prod traffic (how many full traces a key needs before its entries and coverage are
    met, at prod's 115+ sizes per video family) and each symbol's real domain are measured from prod's shape
    snapshot before sign-off (Remaining work 10).
- **R4.** The comparison is one-sided: the template must never be under the full trace, and at most
  **32 MiB** over, for every byte field of every alternative (peak, pool, slots, durable, workspace); the
  numbers of events of nonzero size, and of alternatives, must be equal (an event that evaluates to 0 bytes
  allocates and frees nothing in the replay, as in the Meta allocator, lora.cpp: it keeps its number and
  takes no slot). The periodic checks use the same one-sided comparison.
  Today's `DeferredPlanChecks` (stage_resource_plan.hpp:240-318) compares for equality, keeps plans unchecked
  when its replay throws, and runs after the cached plan has been used; it is reused for scheduling the
  checks, with its comparison replaced by R4's and a throwing replay treated as a failure (R5).
- **What remains, stated plainly.** After R3 a template is used unchecked at values it has not been traced at,
  but only inside the verified range of every symbol and only where every entry the job exhibits has passed.
  Two gaps are left. (1) Entries are covered one by one, not in conjunction: a job may combine two division
  facts, or a division fact and a branch outcome, that were each verified on different jobs. (2) Between the
  verified values a formula could still be wrong. Both need a formula that matched the full trace at every
  verified value and is wrong at an untraced one inside the range. Formulas are not fitted: each comes from an
  operator's shape rule (§6), which R1 checks against LibTorch's own result on every trace and §12's
  differential test checks over random shapes, so such a formula means a rule that is right at every tested
  shape and wrong at an untested one. The periodic check is a sampled detector: it re-traces one use in 64
  and bounds nothing about the uses between; a failure (R5) sends the key to the exact tier. Raw size reads
  in model files are impossible by S1's build check; a `Dim::scalar()` value cannot reach a shape because of
  its type (S1), and if one did by some path the type check missed, R1/R2 would not catch it (they check at
  the trace's own numbers, where the constant is right) but R3's second value would.

**S8. Any failure is loud and safe (R5).** The template is discarded, an error names the first differing
event and its operator, and that key is served by exact traces from then on (§5.6).

**S9. Layout facts are guarded where they are used (12-18, C3).** LibTorch branches on a tensor's cached
layout flags (contiguous, channels-last contiguous, strides like channels-last, non-overlapping and dense)
in model code, in header code (`Tensor::contiguous` returns the tensor itself or dispatches a copy BEFORE
any operator runs: the trace sees no decision in the alias case) and inside kernels (`_to_copy` makes
`empty_strided` or `empty`; TensorIterator orders its output by them). The flags are functions of the sizes
and strides, which are formulas already, and can differ between two bindings of one template only for an
**unsettled** layout: a view or alias of storage that was there, an input, or a fresh output with a derived
size that can be 1. One port of LibTorch's algorithms on formulas (`plan::layout_facts`; the LibTorch 2.13
lines it follows are listed on it and re-read at an upgrade) evaluates them, every comparison a guard
unless proven, when something that can read them first uses the tensor: the outermost non-view operator it
is an input of (the guards carry that operator's name), an `fb::is_contiguous` /
`fb::suggest_memory_format` / `fb::is_non_overlapping_and_dense` query, or the stage's output list. View
rules read no flag and ask for none. Each evaluation is checked against the flags LibTorch holds for the
tensor (R1: a difference fails the trace). A branch on a flag changes a program only through a later
operator or the stage's output, and at the first such use every flag of the tensor is pinned, so a variant
applies only where every flag, and with it every branch, is the same. What escapes is a flag read whose
result reaches neither an operator nor an output, which S1 already refuses in traced sources. The lazy,
unsettled-only form is PyTorch's own for symbolic shapes (SymBool contiguity, guarded when accessed).
Three points the audit of 12-18 added (engine, the S9 audit-fix commit): (a) a header read dispatches
nothing, so the operator that follows may see only a VIEW of the tensor whose flags were read
(`crop.contiguous().transpose(2, 3)`): a tensor a view rule made records the tensor it was made from, and
settling a tensor settles every tensor it is a view of; (b) a guard is asked only of a job that runs the
pass it was recorded in (E20's guard scopes), so facts settled by guards are settled for that pass of the
trace only, and a use in another pass or after the loop evaluates and records again (facts with every
comparison proven are settled for good); (c) a fresh output counts as settled only with contiguous
strides, and a composite that only views (`movedim`, `unflatten`, `pad`) asks nothing at its own call.

**An operator with no rule** makes the trace produce no template; its key is served by exact traces and the
log names the operator. A LibTorch upgrade that adds or renames operators therefore fails safe.

---

## 5. The components

### 5.1 `SizeExpr`: the expression engine
- **Values:** 64-bit integers, checked for overflow. Real-valued expressions for the cost fields.
- **Nodes:** constant; symbol; sum; product; floor division; modulo; min; max; the trace-result atoms
  `Peak(body)`, `Pool(body)`, `Slot(body, k)` and `Workspace(operator use)` (§5.4).
  Ceiling division and align-up are built from floor division.
- **Hash-consed:** equal sub-expressions are one node, and an evaluation computes each node once.
- **Normal form:** constants folded; sums and products flattened and sorted; a sum of products with integer
  coefficients over atoms. It exists for compactness and for recognising equal guards.
  **Correctness never depends on simplification:** evaluation is a tree walk.
- **Symbols** carry what the family declares: a name, a lower bound (≥ 2), an upper bound, and a modulus and
  residue (a latent height from a picture height that is a multiple of 8, a frame count of the form 8k+1).
- **The analyzer** proves a relation always true or always false from the symbols' bounds (interval
  arithmetic) and modular facts. A guard it proves true is dropped; one it proves false makes the trace an
  error. Everything else is kept as a guard and evaluated per job.

### 5.2 `Dim`, `Quantity` and the accessors: how code carries formulas
- **`Dim`** is a size: its value, and its `SizeExpr` (null when constant or outside a trace). Arithmetic on
  `Dim` builds expressions. Outside a trace it is plain integer arithmetic with no allocation.
- **`Quantity`** is the same for bytes, counts and costs. The plan builders' arithmetic is done in it.
- **Reading sizes:** `fb::dim(t, i)`, `fb::shape(t)`, `fb::numel(t)` return `Dim`s from the shadow layout.
  `fb::raw_size(t, i)` returns a plain integer and records the equality guard.
- **Shape-taking operators** have thin wrappers that take `Dim`s and hand the formulas to the trace:
  `fb::view`, `reshape`, `expand`, `empty`, `zeros`, `ones`, `full`, `arange`, `narrow`, `slice`, `pad`,
  `interpolate`, `repeat`, `unflatten`, `randn`. Called with plain integers they behave as S2 describes.
- **Decisions:** comparing `Dim`s returns a plain `bool` from the values and records the guard.
  `Dim::value()` records an equality guard. `fb::min` / `fb::max` build min/max nodes and record nothing.

### 5.2a Loops, regions and branches inside a template
The research is plain that a template per code path is the weak form (§2). A template holds its control flow.

- **Loops: `fb::plan_repeat(count, body)`**, for a loop whose iterations are identical in shape. The sampling
  loop of every family is one (its count the step count), and so is H3's 8,192-row chunking (§1).
  - **AMENDED 12-18 (E20): a middle serves every count that has the loop's head and tail.** A middle is still
    MADE only from a trace with two or more middle passes. Made, it serves counts down to head + tail (it was
    head + tail + 2), because a loop that runs 1 to 6 passes otherwise makes a variant per count. What a lesser
    count would get wrong is asked for where it is found: `bound_free` raises the floor for every reference a
    lesser count could not resolve as traced (a tail pass freeing a middle pass's allocation; a middle pass
    freeing a head pass's or an outside allocation, which needs that middle pass to exist); a guard taken
    inside a middle pass is asked only of a job whose count has the pass (`event_scope`: this generalises
    E14's dropped folded preconditions), and a loop nested in a middle body is not asked for its count on a
    job with no middle pass. Loop counts are checked before guards, so a count outside the bodies is said as
    that. R3 holds the line: each new count class is traced in full and compared (R4) before the template
    answers there. **A loop's output is made before the loop, never by its first pass** (a first pass that
    allocates what no other does is a head pass, and one more exact count).
  - **Branch arms are NOT built (decided 12-18, E20).** Whole-trace variants stand in, as before. The splits
    that arms would have composed were alignment pads, and a pad that only aligns is written so that it
    never decides (the rule above). Arms stay the recorded mechanism for a future real branch that cannot
    be written branch-free; a loop count is not an arm, so arms would not have removed E20's loop splits.
  - The body is traced once and stored once, with `count` as a formula. Two kinds are accepted, both
    measured in the traces (Open questions, Q-D): a **balanced** body (live bytes equal before and after a
    pass) and a **growing** body (every pass leaves the same allocations live: a tile's result, a saved
    hidden state). A body whose passes leave different amounts live is an error.
  - **Evaluation replays passes until the allocator's state repeats, then skips the rest exactly.** The
    state is live bytes, peak, pool, the free-slot multiset and the live allocations' sizes. Best-fit slot
    reuse makes the first passes differ (a balanced pass can take different slots than the one before it),
    so replaying one pass and multiplying is NOT exact; the traces show the state settles after 1 to 3
    passes, after which every pass is the same transition. A free of an allocation made in a skipped pass
    frees the corresponding allocation of the replayed passes, lined up from the loop's end (the last
    skipped pass is the last replayed pass, the one before it the replayed pass before that). For a growing
    body the per-pass rise of live, peak and pool is measured once settled and extrapolated over the
    remaining passes (live and pool rise
    by the kept bytes per pass). Operator invocations and compute are multiplied by `count`. Verified exact
    on every trace of every op where a loop settles (Q-D).
  - **Nested loops** (H3's tile rows inside its temporal chunks; tiles inside rows, with each row's tails
    live across the next row and freed at its end) are skipped level by level: the inner loop is skipped
    within each outer pass by the rule above; the outer loop's passes are then compared by the same state
    (live, peak, pool, free slots, live sizes) and skipped when it repeats; a free that crosses outer passes
    (row tails) is lined up from the outer loop's end exactly as a free across inner passes is. Q-D's
    proof covers today's traces, in which H3's outer passes were not identical (old tiling); equal-stride H3
    traces are captured and `qfix` run on them before sign-off (Remaining work 11).
  - A loop whose first or last iteration differs is up to three calls: the first iteration, the repeated
    middle, the last (or the remainder). A row-chunk loop is the full chunks then the shorter last one; a
    tile grid whose edge tiles blend or stash differently (H3's VAE, Q-H) is first, middle, last per axis.
- **Regions: `fb::plan_region(name, body)`**, a stretch of the trace that is planned on its own.
  - Each alternative of a plan (each tiling candidate, each query-tile setting) is a region, and so is each
    part of a forward that a decision can change (a decode's tile loop, a DiT's one step).
  - A region's interface is what is live when it starts and when it ends (which allocations, with their
    formulas). The trace records it.
  - Decisions inside a region produce variants of THAT region only. Two regions with two variants each are
    four combinations served by four stored variants, not four templates.
- **Branches.** A shape-dependent decision (S1's recorded comparisons, S4's alias-or-copy) inside a region
  is a branch point. A branch point is identified by its code site (the accessor's or rule's caller) AND its
  condition expression (hash-consed, §5.1). So a branch that recurs in every block of a model with the same
  condition (the NVFP4 padding on the same row count, §1) is one decision, not one per block; the same site
  met with a different condition (the padding on video rows and on audio rows, or on each UNet level's
  rows) is a separate branch point. Each branch point has at most two arms.
  - **Separable branch points compose, they do not multiply.** An arm that leaves the region with the same
    interface as its sibling (below) is a local stretch of events between two fixed points; at evaluation
    each branch point picks its arm and the events are concatenated, and the replay computes the allocator's
    state over the result, so any combination of stored arms is evaluated exactly without having been traced
    as a combination. Four independent NVFP4 padding sites therefore need eight arms (two each), not sixteen
    combinations. (Whether a combination never traced is RIGHT is R3's conjunction gap, §4.)
  - Only an arm that changes the interface makes a **variant** of the enclosing region. §5.6's limit is 8
    stored variants per region; a 9th sends the key to the exact tier and the log names its branch points.
  - How many arms and variants prod's sizes produce per region is measured from prod's shape snapshot before
    sign-off (Remaining work 10).
  - The traced side is stored as one arm with its condition. A job whose numbers take the other side is
    traced, and the new arm is attached at the branch point (a trace tree). The stretch before the branch is
    shared.
  - An arm must leave the region with the same interface as its siblings. If it does not, the region is not
    separable there, and the arm is stored as a variant of the enclosing region.
- **The list of alternatives is computed per job by the same plain code as today** (the tile candidates of a
  size, the batch sizes to try). It is arithmetic, it needs no trace, and each alternative it names is looked
  up as its own region with the tile size and batch as bindings. A size with 9 candidates and a size with 15
  use the same stored regions.
- These replace the two `replay` skips in tiled_vae.cpp, and give LTX's `decode_tiled` and the upscaler the
  same (each its own tiling scheme, §5.8).

### 5.3 `PlanTrace`: the one tracer
One scope that owns the Meta allocator hook, the operator observer, the shadow-layout table, the event list,
the guards, and the one copy of the live/peak/graph-pool simulation.

- **Shadow layouts** are kept per tensor (keyed by its `TensorImpl`, validated by a weak reference so a reused
  address is never mistaken for a live tensor). A tensor with no entry (a weight, a constant) is all constants.
- **The observer** is an `at::RecordFunction` thread-local callback, installed for the scope, needing inputs
  and outputs. At an operator's start it records the inputs' layouts; at its end it applies the rule to the
  outputs and performs R1.
  - The outermost operator that has its own rule owns the call; operators nested inside it are not ruled
    again.
  - A transparent composite (§6) is passed through, and its nested operators are ruled.
- **Allocation attribution.** The allocator records each allocation with a sequence number. At the end of the
  operator that made it, each output tensor's storage context names its allocation, and the allocation's
  formula is `align(elements of the tensor's layout × item size)` (for `resize_`, the grown output's layout).
  - Our own Meta kernels and managed operators create their outputs and temporaries through `fb::empty` and
    the other wrappers, so each is its own ruled operator.
  - A library workspace (`MetaOperatorPlanningScope::workspace`) is recorded as `Workspace(operator use)`,
    identified by the operator-use record it was made under, never by its shape or dtype. Its event is kept
    when it evaluates to 0 bytes (the kernel needs no scratch at that geometry): a 0-byte event allocates and
    frees nothing in the replay, and R4's event count compares the events of nonzero size, so a workspace that
    vanishes at some geometries is neither a branch nor a mismatch.
  - R2 is checked at each operator's end.
- **Frees** are recorded when the `Allocation` object is destroyed, as today.
- **Library operators** (convolution, attention, Sage, NVFP4, fused kernels) record an **operator use**: the
  kind, the geometry as formulas, and the flags. Their output layouts come from their own code, now in `Dim`.
  **Every allocation a library operator makes while it plans or runs** (its workspace, flash attention's
  split-KV buffers, cuBLASLt scratch) is recorded as the operator use's, and at evaluation comes from the
  operator prepared for the evaluated geometry (§5.5), not from a formula: those sizes follow the kernel's
  own choices (occupancy, SM count), which are made in floating point and per card.
- **The simulation** (live, peak, best-fit graph pool, slot sizes) runs online during the trace, as today, and
  again per job on the evaluated event list. It is the same function, with the free slots in an ordered
  multiset (today's is a linear scan; best fit over slots of equal size is interchangeable, so the peak and
  pool are the same, and Q-F measured the multiset 5x faster on the H3 DiT).
- `MetaAllocationTraceScope` and `ResourceLiveness` both become thin uses of `PlanTrace`. The hand-written
  plans (`ResourceLiveness::tensor(shape, dtype)`) record events directly with `Dim` shapes.

### 5.4 `PlanDraft` and `PlanTemplate`
- **`PlanDraft`** is what a family's trace code fills in place of `StageResourcePlan`: the same fields, with
  every byte, count and cost field a `Quantity`. The builders' existing arithmetic carries over
  (`finish_trace`: output bytes; pool = `Pool(body)`; activation = `Peak(body)` − output − library workspace).
  One `finish_trace` in `PlanTrace` replaces the copies in every builder.
- **A body** is one traced region: its events, repeat regions and operator uses. Alternatives that share a
  forward (resident and streamed depths from `modes()`) share a body. Each tiling candidate has its own.
- **`PlanTemplate`** holds: the symbols; the regions, each with its arms and their conditions (§5.2a); one
  draft per kind of alternative (constant fields as values, shape-dependent fields as expressions over the
  symbols and the regions' atoms); R3's state per template and per arm: the entries passed, and each
  symbol's verified values (§4).
- **`evaluate(bindings)`**:
  1. checks the range and modular facts, and walks each region's branch conditions to pick its arms (an arm
     not yet stored means this job is traced, and its trace adds the arm);
  2. evaluates the operator uses' geometries, and takes their prepared operators and workspace bytes from the
     process-wide operator cache (§5.5);
  3. evaluates the events and replays the simulation over them (loops replayed until their state repeats,
     then skipped exactly, §5.2a), giving `Peak`, `Pool`, `Slot`;
  4. evaluates each alternative's fields into a `StageResourcePlan`.
  The result has the same fields a full trace produces, operator plans included.

### 5.5 The operator cache
- `prepare_convolution`, `prepare_attention`, `prepare_linear` and `prepare_sage_attention` already cache per
  exact geometry, through weak references kept alive by the plans that use them.
- They get one process-wide strong LRU (4,096 entries per kind) in front, so a prepared operator outlives the
  plans that used it. A prepared operator holds a library plan and descriptors and its workspace SIZE, not a
  workspace (convolution_plan.hpp: `workspace_bytes()`; the workspace is allocated at execution from the
  arena), so the LRU holds host memory only, bounded by its entry count.
- An evaluated geometry not yet in the cache is prepared on the plan worker that evaluated it, once per
  process. Preparing a whole VAE's convolutions measured at most ~0.1 s (§1).
- Execution is unchanged: the committed plan carries operators for the job's exact geometry.

### 5.6 `PlanKey` and `PlanCache`
**`PlanKey`** is built from typed fields only.
- Added by PlanKey itself: the family and op; the card's MODEL (`kernel_tuning::card_model`, not its index or
  UUID, so identical cards share); the workspace grant; cuDNN determinism and TF32, cuBLAS TF32; the weights'
  LAYOUT hash (names, shapes, dtypes; LoRA factor shapes included; never contents or labels).
- Added by the family through typed setters (`flag`, `choice`, `count`, `layout`): the settings that change
  which code runs, and the job's structure (how many prompts, references and keyframes; which sizes are 1).
- Sizes are not in the key; they are the bindings. There is no free-text setter. `generate_plan_signature`
  is deleted.
- **A guarantee today's code only asks for, made enforced:** `generate_plan_signature`
  (stage_resource_plan.cpp:509-545) is a hand-written list of fields, and a comment
  (stage_resource_plan.hpp:296-302) asks that every new `GenerateParams` field be added to it; nothing checks. Its replacement is a registry, one
  list per family, that names every request field (`GenerateParams` and the stage inputs) as exactly one of:
  a key field, a symbol, or irrelevant to the plan (with the reason in a comment). **The struct and the
  registry are one list:** `GenerateParams`' fields are declared through an X-macro,
  `FB_GENERATE_PARAMS(X)`, each entry `X(type, name, default, plan class)`; the struct's members and the
  registry are both generated from it, so a field cannot exist without a plan class, and adding one forces
  choosing it. A family's `spec()` reads request fields only through the registry's accessors, which take the
  family and assert, at each read, that the field is not marked irrelevant for it (a read is a table lookup).
  `GenerateParams` (include/foxburrow/pipeline.hpp:76-355) has about 100 members with long comments, some
  with no default and some with commas in their types; the X-macro needs a parenthesised-type form and a
  no-default form, and keeps the comments (Remaining work 14 measures the migration). The stage inputs need no entry:
  every dimension of every input tensor is a symbol or a constant of the key by construction (§5.7 `spec()`).

**`PlanCache`** is one burrow-wide cache with two tiers.
- **Template tier:** key → one template. Each of its regions holds at most 8 stored variants (§5.2a) (PyTorch's own limit for
  specialised versions of one function, §2). A region that would need a 9th logs an error naming it, and that
  key is served by the exact tier. With loops and branches held inside the template this limit is an alarm
  for a size that got pinned to one value, not a working budget. (12-18, E20: the discard at the limit lists
  what every variant was made for, `VariantState::created_by`, the refusals of the trace that made it. A
  frozen size shows as one guard site again and again; a real split shows its loop or its site. The message
  no longer guesses.)
- **Exact tier:** key + bindings → the plans of a full concrete trace (today's behaviour, with correct keys).
  It serves training, any key whose template failed S5-S8, and any key past the variant limit.
- **Memo:** key + bindings → evaluated plans (4,096 entries), so a repeated shape skips even the evaluation.
  Each entry records the template generation it came from; a template discarded by R5 bumps its key's
  generation, and every memo entry of an older generation is dropped at once. Every memo hit counts as a use
  toward the periodic check.
- One build per key and bindings at a time (the shared-future scheme `ResourcePlanCache` has now).
- Holds R3's verification and the periodic checks (`DeferredPlanChecks`, already written).

### 5.7 `PlanFamily`: one interface for every family
```
class PlanFamily {
    // The typed key; the symbols with their values, bounds and moduli; the stage inputs as layouts.
    virtual PlanSpec spec(const Stage&, const Gpu&, const std::vector<torch::Tensor>& inputs) const = 0;
    // Runs the model code once inside a PlanTrace and fills one PlanDraft per alternative.
    virtual void trace(const PlanSpec&, PlanTrace&, std::vector<PlanDraft>&) const = 0;
    // The per-job parts: retained components, prepared models, LoRA factor owners, host owners.
    virtual void finish(std::vector<StageResourcePlan>&, const Stage&) const;
    // false: this family is served by the exact tier only.
    virtual bool templated() const { return true; }
};
std::vector<StageResourcePlan> plan_stage(const PlanFamily&, const Stage&, const Gpu&, inputs);
```
- `plan_stage` is the only entry point: spec → memo → template (guards, evaluate, R3) or trace → finish.
- `finish` replaces the three "attach the owners" copies.

---

### 5.8 The memory model of a tiled decode (ours; none is published)
Four loops tile in space today, in three schemes, and one tiles in time (H3's temporal chunks, last bullet). Each keeps its own scheme: moving one onto another changes its
output (as Q-H does for the H3 VAE, by owner decision), so no other move is part of this design.
- **Overlap and blend, `tile_starts`** (include/foxburrow/tile_starts.hpp): the SDXL-class decode and encode
  (tiled_vae.cpp: every tile the same shape, blended through a canvas) and the H3 video VAE's spatial tiles
  (minimax_h3_vae.cpp `decode_tiles`: each tile blended with its neighbours' stashed tails, so a tile axis
  has four kinds, first, repeated middle, the one before the last, last: Q-H, §5.2a). Count: `1` when the
  tile covers the extent, otherwise `1 + ceil((extent − tile) / stride)` with
  `stride = max(1, minimum stride, tile − overlap)`. The starts stay on the latent lattice when `extent`,
  `tile` and `overlap` are multiples of the minimum stride (H3: 64 and 256 are multiples of 16).
- **Core and halo, copied** (ltx_vae.cpp:342 `decode_tiled`): cores of `spatial_step` latents, each decoded in
  a window of `min(extent, step + 2 x halo)` moved inside the picture at the edges, so every window has the
  same shape; the core is copied into the result, nothing is blended. Count `ceil(H / step) x ceil(W / step)`.
  The first window is its own body (the result canvas is allocated inside it, after its decode, while the
  decoded window is live); the rest are one repeated body (the copies are views and `copy_`, which allocate
  nothing; the window's `.contiguous()` allocates in every pass alike).
- **Equal padded tiles** (upscaler_cache.cpp:433): tiles of `th x tw` (the whole side when it is at most
  `tile + pad`), padded by `min(pad, side − 1)`; count `ceil(h / th) x ceil(w / tw)`; one repeated body.
- **Temporal chunks** (minimax_h3_vae.cpp `decode_temporal`, around the H3 spatial grid): the latent frames
  are cut into chunks whose count is computed from the frame count with `%`, `min` and a minimum of one
  chunk. The first chunk allocates the decoded buffer and blends nothing; the middle chunks repeat; the last
  is clipped by the frame count and flushes the stashed overlap. It is first, repeated middle, last (§5.2a),
  with the chunk count a formula written in `Dim` with `fb::min` and floor division (its plain-integer code
  moved to `Dim` with the rest of the H3 VAE, §11), the spatial grid nested inside each chunk.
The trace checks each count formula against the list the code built.
- **A tiled decode is four parts**, each a region:
  1. the canvas (the accumulator and the blend weights, or the result tensor), sized by the whole picture
     (allocated before the tiles in tiled_vae.cpp, inside the first window in LTX: above);
  2. the full tile groups: one body of `tile batch` tiles, repeated `floor(tiles / tile batch)` times;
  3. the last, smaller group when `tiles mod tile batch` is not zero: one more body;
  4. the finish (the division by the weights, the crop).
- **A tile group's body depends on the tile size and the batch, not on the picture size**, because every
  tile has the same shape, except on an axis the tile covers: there the tile is clamped to the picture
  (`tile_h = min(tile_size, Hl)`, tiled_vae.cpp:97) and that side is a symbol of the body. So one stored body
  serves every picture that uses that tile size, and its convolutions are the same prepared operators.
- **The peak** is the replay of those parts in order: the canvas stays live under the tile body's own peak.
- **LTX's windows in time** (ltx_vae.cpp, `decode_window_frames`) are a second loop inside each layer: the
  window length is `max(2^30 bytes / bytes of one frame, 4 × halo)`, a formula of the shape, and "the clip
  fits one window" is a branch. Both are held as §5.2a describes.
- **What the scheduler gets** is unchanged: one alternative per candidate tile size and batch, each with its
  durable and workspace bytes, from which it picks the largest tile that fits the card.

## 6. Shape rules: every operator the engine calls

The inventory is from the 62 model and pipeline sources (39,463 lines): 86 LibTorch free functions and 101
tensor methods, plus the arithmetic operators. Rules are written per class. Each rule is a few lines over
layouts; R1 checks it on every trace and §12's differential test checks it against LibTorch over random
shapes.

| Class | Rule | Operators |
|---|---|---|
| Elementwise, one input | output layout = input layout | silu gelu sigmoid tanh sin cos exp log sqrt rsqrt abs neg floor ceil round reciprocal square relu leaky_relu softplus acos isnan isfinite logical_not nan_to_num clamp clamp_min clamp_max pow(scalar) softmax, and their in-place forms |
| Elementwise, broadcasting | sizes broadcast dimension by dimension; two different non-constant expressions meeting record an equality guard | add sub mul div pow where addcmul masked_fill logical_and logical_or bitwise_and bitwise_right_shift eq gt, the arithmetic operators, and their in-place and `_out` forms (an `_out` form grows the output through `resize_`) |
| Reductions | reduced dimensions removed or kept as 1 | sum mean std amax max min median norm linalg_vector_norm any all argmax cumsum cumprod aminmax topk (its `k` a constant) |
| Matrix products | `[..., n, m] × [..., m, p]`, batch dimensions broadcast, inner sizes guarded equal | mm bmm addmm baddbmm matmul linear outer einsum (own rule from its equation) _scaled_mm |
| Joining and splitting | sum along the joined dimension, others guarded equal; pieces from the split size | cat stack split unbind chunk (own rule: its piece count is a guard) |
| Views | sizes, strides and offset computed as expressions; no allocation | view view_as reshape (own rule, below) flatten unflatten squeeze unsqueeze transpose t permute movedim expand expand_as narrow slice select as_strided detach real |
| Indexing | the output's sizes from the index layouts | index index_select index_put_ index_copy_ gather scatter_ put masked_select and nonzero (data-dependent: no rule, never in a traced path) |
| Copies and casts | output layout = input layout, contiguous; a no-op when LibTorch aliases | to clone contiguous (own rule) copy_ |
| Factories | sizes from the wrapper's `Dim`s | empty zeros ones full randn arange linspace eye tensor from_blob empty_like zeros_like ones_like full_like randn_like empty_strided |
| Padding and resampling | each padded side added; output size from the given size or scale | pad constant_pad_nd reflection_pad2d upsample_nearest2d upsample_bilinear2d avg_pool2d pixel_shuffle pixel_unshuffle roll flip repeat repeat_interleave (with an integer count) meshgrid |
| Normalisation | output = input; our Meta kernels' scratch tensors through `fb::empty` | layer_norm group_norm native_layer_norm native_group_norm native_batch_norm |
| Library operators (ours) | output layout and an operator use, from our own `Dim` code | convolution conv1d conv2d conv3d conv_transpose1d, managed attention (flash, efficient, math, Sage), NVFP4 linear, FP8 fused kernels |
| Scalar readers | never in a traced path; an error if reached | item equal searchsorted linalg_cholesky cholesky_inverse result_type |

**Composites with their own rule** (their decomposition reads size values): `reshape` and `flatten` (alias or
copy, decided by LibTorch's `computeStride` algorithm on the shadow layout, each comparison a guard),
`contiguous`, `chunk`, `einsum`, `repeat_interleave`.
**Transparent composites** (their decomposition reads ranks, dtypes and optional arguments only; their nested
operators are ruled): linear, matmul, softmax, split, stack, meshgrid, where, clamp, to, expand_as, view_as,
movedim, std, norm, pad, layer_norm and group_norm (ours), and the arithmetic operators.

**Backward operators** (autograd nodes) are not ruled. Training is served by the exact tier (§7).

---

## 7. Every family

Symbols are declared by each family's `spec()` with bounds and moduli. A size of 1 is a constant and part of
the key's structure (S3). "Structure" below means typed key fields.

| Family and op | Symbols | Structure in the key | Notes |
|---|---|---|---|
| **SDXL** text encode | none (every chunk 77 tokens) | number of prompts, chunks per prompt, per chunk its tokens, TI overrides and emphasis-rows flags | hand-written plan moved to `Dim`; C kept structural (measured 12-17, §Remaining work) |
| **SDXL** denoise (base, hires) | latent `LH`, `LW`; batch width `B`; chunks `C`; steps `S` | sampler class, cache interval on/off, regional prompt count, UNet layout, fp8 settings, query-tile alternative | the two attention query-tile alternatives stay two bodies |
| **SDXL** VAE decode/encode | latent or pixel `H`, `W`; tile batch | VAE layout, tile size and overlap settings | each tiling candidate is a body; tiles through `plan_repeat` |
| **SDXL** upscale (ESRGAN) | input `H`, `W`; batch | RRDB layout, tile pad, tile override, channels-last | tiles through `plan_repeat` |
| **Anima** text encode | Qwen tokens and T5 tokens per prompt | number of prompts, schedule and region structure | |
| **Anima** DiT | latent `LH`, `LW`; text tokens; steps `S` | DiT layout, Sage/fused/cfg-interval/fbcache settings, regions | |
| **Anima** VAE, hires encode, init latent | pixel or latent `H`, `W` | VAE layout, tile settings | as SDXL VAE |
| **MOSS** text encode | tokens per prompt | number of prompts, reference count | |
| **MOSS** DiT (base, hires) | latent `LH`, `LW`; text tokens; each reference's `RH`, `RW`; steps `S` | DiT layout, reference count, LoRA factor layout | |
| **MOSS** VAE decode, hires encode, ref encode, init latent, ESRGAN | `H`, `W` | VAE layout, tile settings | the 3,503-build op of §1 |
| **H3** text encode | text tokens `T` | encoder layout, cached-embedding flag, stream setting | resident and streamed bodies |
| **H3** image encode | each keyframe's and reference's `H`, `W` | counts of keyframes and references, refine pass | |
| **H3** DiT (first pass, refine) | `LT`, `LH`, `LW`; text tokens `T`; audio length `A`; each reference grid; steps `S` | DiT layout, keyframe and reference counts, refine flag, VDN/Sage/veda/fbcache settings, LoRA factor layout (Veda on: exact tier, Q-E) | `h3_vdn_min_frames` and the "≤ 5 s stays resident" rule are guards on `LT` |
| **H3** VAE decode, audio decode | latent `LT`, `LH`, `LW`; audio `A` | VAE layout | |
| **LTX** text encode, connect | context tokens `T` | negative-prompt flag, encoder layout | the five output-projection alternatives (resident, or streamed in 512/256/128/64 rows) stay five alternatives over one body |
| **LTX** DiT | `LT`, `LH`, `LW`; context tokens `T`; audio length; steps `S` | negative-prompt flag, I2V flag, DiT layout, Sage/eta/fbcache/schedule settings, resident and stream lists, LoRA factor layout | |
| **LTX** VAE decode/encode, image encode | `LT`, `LH`, `LW` | VAE layout | spatial and temporal tiles through `plan_repeat`: the 5.8 s op of §1 |
| **LTX / H3** video encode (NVENC) | — | — | not a cached plan today (it reads the live NVENC pool); unchanged |
| **Z-Image** text encode, DiT, VAE | latent `LH`, `LW`; text tokens; steps `S` | DiT layout, weight format (bf16, fp8, MXFP8) | not served by Glucose's cards (Q-G); needs tracing on a burrow that serves it before it is templated |
| **Tagger** | grid `GH`, `GW` | JTP-3 layout | the seat sizing evaluates the template per grid in place of ~5,000 traces |
| **Embedder** (Gemma vision) | patch grid `PH`, `PW` | layout | |
| **Text embedder** (Qwen3) | batch `B`, tokens `T` | layout | |
| **Background remover** | none (fixed 1024×1024) | layout | one exact plan |
| **Training** (SDXL and Anima: segment, text, latents, preview, validate) | — | batch shapes of the segment, adapter type and rank, checkpointing, graph and micro-batch modes, optimizer | **exact tier** (`templated()` false) |

**Why training is on the exact tier.** Its plans replay forward, loss, backward and update with autograd.
Backward operators are LibTorch's derivative formulas, which pass concrete sizes between themselves; ruling
them would mean rules for every backward operator. Training's sizes are the trainer's fixed aspect buckets
(`bucket_shapes`, train_dataset.cpp:97) and repeat exactly from segment to segment, so the exact tier with a
correct key reuses every plan after its first build. Today every segment rebuilds.

---

## 8. Kept on disk
REPLACED 12-18 (to-do plan `plan-missed-items-2026-12-18.md`, "DESIGN 2.3", §2-§8 there; the header comment of
`include/foxburrow/plan_store.hpp` is the short form). In brief:
- **Where:** `<[dirs] cache>/plans/<build id>/`, with `k/<sha256(key text)>.key` (a key's text, its
  exact-only verdict, and per variant the name of its body and its R3 state; small, rewritten as verification
  grows) and `v/<sha256(body)>.var` (a variant's body, written once, named by its contents). A process holds
  a shared lock on its directory; another build's directory whose lock can be taken is removed at startup.
- **The build id** is a SHA-256 over the ELF build ids of every ELF file mapped at startup (their paths
  too), the CUDA runtime, driver API, cuDNN and cuBLASLt versions and the kernel driver's version line. No
  file times or inodes.
- **Format 8:** magic (`FBPK`, `FBPV`), format, payload length, payload (varints; zigzag for signed;
  doubles 8 bytes), the payload's SHA-256. A file failing any check is logged with its consequence, removed,
  and what it held is traced again.
- **Budget:** `[caches] plan_disk_cache_gib` (on at 4 GiB when absent; -1 off; 0 no limit). Past it the least
  recently used keys are removed, then every body no key names.
- **Not stored:** anything per job (a traced plan carrying components, transfers or prepared models is
  refused where it would enter the cache: `plans_of`), library operators (prepared again from the evaluated
  geometry), and exact-tier plans (no compiled program to prepare operators from; the earlier text promised a
  `.exact` file, which was never built and is withdrawn). A model with no symbol is a template and is stored.
- **Read** lazily, the first time a key is asked for; a load is a use for the budget.

---

## 9. What is deleted
- `ResourcePlanCache`, `shared_resource_plans`, `shared_model_plans`, `Stage::resource_cache_`,
  `cached_resource_plans`: replaced by `PlanCache` and `plan_stage`.
- `generate_plan_signature`, `DenoiseTemplateKey`, `sdxl_denoise_template_key` and every per-site key:
  replaced by `PlanKey`.
- `MetaAllocationTraceScope`'s and `ResourceLiveness`' own simulations: one copy in `PlanTrace`.
- The per-builder `finish_trace` arithmetic: one in `PlanTrace`.
- The two `replay` skips in tiled_vae.cpp: `plan_repeat`.
- The copies of overlap-and-blend tile-start arithmetic: one `tile_starts` (§5.8). Done: tiled_vae.cpp's
  `compute_tile_starts` and the H3 VAE's slack-spreading `split_tiles` (04269546). LTX's core-and-halo and the
  upscaler's padded tiles are different schemes and stay (§5.8); the upscaler's tile geometry, written in
  both upscaler_cache.cpp and realesrgan.cpp (§0), becomes one function both call.
- `prewarm_h3_dit_resource_plan` and its std::async: the DiT's plan is an evaluation.
- Commit 85ad69c6's bucket logic (`kH3DitTextBucket`, `kLtxDitContextBucket`, the padded inputs): already
  removed (555f60dc). Its `h3_build_pack` de-duplication stays.
- Commit 93ed4f6c's `plan_cache_store.hpp` (a header with no implementation): replaced by the store of §8,
  which keeps its definition of the build hash. The `ConvolutionPlan::workspace_limit()` / `tuned()` and
  `LinearPlan::workspace_limit` fields it added are removed: operators are prepared from evaluated
  geometries, never restored from disk.

---

## 10. Decisions and their reasons

| Decision | Reason |
|---|---|
| Our own symbolic layer; c10's is not used | Probe 1: 74 of 84 operators fail in C++ without Python |
| The trace stays concrete, with formulas beside it | every LibTorch kernel, Meta kernel and allocator path keeps working; every formula is checked against a real number as it is made (S5, S6) |
| Size reads enforced at build time, not hooked at run time | LibTorch's only run-time hook needs the Python dispatch key. The owner kept the build check (2026-12-16); it costs build time only |
| 0/1 specialisation | removes the guards broadcasting and contiguity would otherwise need (PyTorch's own choice) |
| Tolerance: never under, at most 32 MiB over | the owner's "within a few dozen MB"; one-sided, so at every verified signature a template is never under the full trace (what remains between periodic checks: §4) |
| R3: verify before use along each new dimension | a template has proved itself on real traces before the scheduler relies on it |
| Loops and branches inside the template, regions planned independently | the research (§2): specialise-and-guard recompiles on every size change; PyTorch, Tempo and SoD2 all keep the control flow in the program |
| 8 stored variants per region, then the exact tier (separable arms compose and do not count) | PyTorch's `recompile_limit` default; a region whose interface changes more often has a size pinned to a value |
| Our own memory model for tiled decoding (§5.8) | none is published (§2); the engine's traced tiled decode is already exact, and the model keeps it exact per job |
| Training on the exact tier | §7 |
| Prepared operators cached in the process, not on disk | they are live library objects; ~0.1 s per model per process |
| Card model in the key, not the card index | identical cards share templates and plans |
| Static offset planning is not part of the plan system | it changes how the arena places tensors at run time, which is the arena's design; this design leaves the arena's behaviour exactly as it is, with the same sizes arriving in the same order |
| LibTorch stays at 2.13 for this work | an upgrade is its own task; an unknown operator fails safe (§4) |

---

## 11. Order of writing (one pass with the rest of the plan, after sign-off)
1. `SizeExpr` and its analyzer; `Dim`, `Quantity`, the accessors and wrappers; the AST check.
2. `PlanTrace`: observer, shadow layouts, allocation attribution, the one simulation, repeat regions; the
   shape rules of §6; our Meta kernels and managed operators moved to `Dim`.
3. `PlanDraft`, `PlanTemplate` and its evaluation; the operator cache's LRU.
4. `PlanKey`, `PlanCache` (both tiers, the memo, R3 and the periodic checks), the disk store, `PlanFamily`,
   `plan_stage`.
5. Every site of §0 moved onto `PlanFamily`, and everything in §9 deleted.
6. Model code moved to `Dim`, family by family, in the order of §1's measured cost: H3 (text, DiT, VAE
   decode, the VAE decode as Q-H's A/B decides), SDXL (denoise, VAE, CLIP), LTX (VAE decode, DiT, text), MOSS, Anima, upscaler, tagger, embedders.
   The AST check is switched on for a family's files as that family is moved.
   Scale: about 3,600 lines in src/ call a size-like method (`size`, `sizes`, `numel`, `nbytes`, `dim`),
   container calls included; the ones on tensors in traced code are the ones changed.

Every family is correct at every step: a family not yet moved is served by the exact tier with its new key.

---

## 12. Tests and acceptance (in plan section 5, after the audit)
- **No cost when a job runs:** outside a trace the accessors return the plain number and no observer is
  installed. Accepted: the testset's per-stage run times within noise of the current build.
- **Rules, differential:** a unit tool runs every rule of §6 against LibTorch on meta tensors over random
  shapes and compares layouts. Seconds of CPU.
- **Expressions:** the analyzer's proofs and the evaluator against brute force over small ranges.
- **Agreement:** for each family, template answers against full traces across §1's prod distributions of
  size, frames, tokens and steps. Accepted: never under, at most 32 MiB over, equal event and alternative
  counts, on every sample.
- **Reuse:** traces per op over a testset run and a prod-shaped run. Accepted: a trace only on a new code path
  or a symbol's first variation; for each templated op, one template per key and at most 8 stored variants in any region.
- **OWNER RULING 12-17:** the 2 ms figure below was my own acceptance number (design v3, 12-16), never an
  owner requirement. Speed work is NOT a gate: complete every larger item and the whole plan first; evaluation
  time is measured and reported, not chased, until then. (State at the ruling: SDXL 0.6-0.85 ms of CPU work,
  1.3-2.1 ms on an idle-clocked core; LTX text 0.6 ms; every other op under it.)
- **OWNER RULINGS 12-17 (later the same hour):**
  1. DEADLINE: SDXL, MOSS, Anima, H3 and LTX fully ready on the new plan system within a few hours.
  2. PERFORMANCE BAR: the new system must not be generally worse than the old plan system; finer speed
     work waits until after release. (The old system's per-job planning was the 14-40 ms full-trace and
     ResourceLiveness path; template answers are 0.6-2 ms, memo hits ~0.)
  3. ORDER: complete the larger items and the whole plan before any performance nitpicking.
  4. NO TESTS AND NO BUILDS until the ENTIRE plan is written in code: every piece, every stage. (Round 18's
     build and run were stopped at this ruling; glucose was not restarted.)
- **Time:** stage Ready to plan, per op, against §1. Accepted: a template evaluation takes at most 2 ms at the
  99th percentile for every op, measured on Glucose (measured so far, Q-F, as a replay bound only: SDXL denoise,
  Anima DiT, MOSS VAE decode, LTX VAE decode, H3 DiT, LTX DiT and the H3 VAE decode on its old tiling; every
  other op, and the real evaluator at p99, is Remaining work 2).
- **Safety:** a size read through `Dim::value()` pins its template; a raw `Tensor::size` in a model file fails
  the build; a rule deliberately broken is caught by R1; an operator with no rule sends its key to the exact
  tier.
- **Disk:** a restart reloads templates with their verification state; a changed binary removes the old
  directory.
- **End to end:** the canonical testset unchanged; no OOM; no stage reserves more than 32 MiB over what the
  current build reserves for the same job.

## 13. How to run the proofs, and what a new family needs

Every answer in "Open questions" was measured with the tools below. They must be rerun, and pass, whenever a
family is added or a family's model code changes, before that family is templated. The tools live in
`tools/testset/plan_paths/`.

### 13.1 Capturing traces (Glucose)

Run from the repository root (`~/dev/foxburrow-cpp`). Restarting a burrow is allowed on Glucose (the dev
host) only; never capture on Sucrose, Maltose or Carbohydrate without the owner's order.

1. Turn tracing on: add `plan_trace_dir = /home/makefoxbot/dev/foxburrow-cpp/logs/plan_traces` under
   `[scheduler]` in `conf/foxburrow.ini`. With it set, every plan build writes its whole trace there
   (`PlanStructureScope`, lora.cpp). It is off in normal service: remove the line afterwards.
2. `sudo -n systemctl restart foxburrow.service`, then **wait until `http://127.0.0.1:15888/` answers**
   (about 20 s) before sending jobs. Started too early, every job fails with "connection refused"
   (2026-12-16, run 4f97b4a2).
3. Run the job set: `python3 tools/testset/run_testset.py --config <ini>`. The config is passed with
   `--config`, not as a bare argument. `plan_paths.ini` runs `fb_plan_paths.jsonl`; copy it and change `set =`
   to run another job set (e.g. `coverage.jsonl`). `run_deadline_s` must cover the set. Relative paths in the
   ini (`set`, `output_dir`, `daemon_log`) resolve against the ini's own directory (run_testset.py:557-572):
   keep a copy beside `plan_paths.ini`, or make those paths absolute.
4. Remove the `plan_trace_dir` line and restart again.

One background script does all four steps. The tracing line carries a marker so cleanup removes only the
line it added, and cleanup runs however the script ends (`trap`). conf/foxburrow.ini is not in git (only
its `.example` is), so a failed cleanup would leave tracing on with no history to restore from:
```
#!/bin/bash
# usage: capture.sh <ini>   (the testset config, e.g. tools/testset/plan_paths/plan_paths.ini)
ini=${1:?usage: capture.sh <ini>}
cd ~/dev/foxburrow-cpp || exit 1
mkdir -p logs/plan_traces   # the trace writer (lora.cpp:1323) does not create it
cleanup() { sed -i '/# plan-trace-capture$/d' conf/foxburrow.ini; sudo -n systemctl restart foxburrow.service; }
trap cleanup EXIT
sed -i '/^\[scheduler\]$/a plan_trace_dir = /home/makefoxbot/dev/foxburrow-cpp/logs/plan_traces  # plan-trace-capture' conf/foxburrow.ini
sudo -n systemctl restart foxburrow.service || exit 1
ok=0; for i in $(seq 1 120); do curl -s -o /dev/null -m 2 http://127.0.0.1:15888/ && { ok=1; break; }; sleep 5; done
if [ $ok = 1 ]; then python3 tools/testset/run_testset.py --config "$ini"; else echo "daemon never answered"; exit 1; fi
```
A SIGKILL or power loss skips the trap: check `grep plan-trace-capture conf/foxburrow.ini` after any
interrupted capture. (The ini reader strips a `#` or `;` comment that follows a value after whitespace, src/config.cpp:620-628, so
the marker does not reach the value.)

A trace file is named `testset-<run>-<job index>~<stage>.<op>.cuda<N>[.ahead].trace` (`.ahead`: a plan
built ahead of its stage, e.g. the H3 DiT's while its text encodes; its first trace can be empty). On
Glucose `cuda0` is the RTX 5090 and `cuda1` the RTX 5080 (CUDA's fastest-first order, not nvidia-smi's; the
daemon log's "registering worker ... on cuda:N (<card>)" line says which, so check it on any other host). The tools find each trace's
job (model, width, height, frames, steps) in `logs/testset/<run>/selected_jobs.jsonl`, which the runner
writes, so traces from any number of runs and job sets can share one directory. The file format (`T`, `E`,
`D`, operator ids, `a<asked>/<charged>`, `f<n>`, `r`/`q`, `g<t>.<n>`) is documented in
`include/foxburrow/meta_allocation_trace.hpp`.

**Traps found while building the tools** (each once gave a wrong answer):
- Meta allocations are numbered **from 1** (`++trace.allocations` runs before the index is taken);
  ResourceLiveness allocations (`r`/`q`) from 0.
- The `asked` bytes are already rounded up to 512. A tensor's bytes are `align512(numel x itemsize)`.
- `traces.py` caches parsed traces in the temp directory keyed by `PARSER_VERSION`, path, size and mtime.
  **Bump `PARSER_VERSION` on any parser change**, or the old parse is served.
- A trace's structure signature is a blake2b digest: Python's `hash()` of strings changes between processes.
- Traces differ between card models (5080 vs 5090: workspace sizes and LTX streaming). Compare traces of one
  card model only; the card model is in the key. `qb` and `qc` group by card (since e46643aa); for the
  other questions pick a card with the substring (`cuda0.` or `cuda1.`).

### 13.2 The questions (`prove.py <trace dir> <question> [file-name substring] [--why]`)

The substring picks an op, a model or a card (e.g. `sdxl_denoise_base.cuda1`, `ltx_dit_sample`); it is the
first argument after the question that does not start with `--`, and flags may go anywhere. Python buffers the
output when it is redirected to a file, so a long run prints nothing until it finishes. Runs over every op
take up to about 50 minutes of CPU: they are offline analyses, run in the background and only when needed;
prefer one op (a substring) at a time, which takes seconds to minutes.

| Question | What it checks | Passes when | Result 2026-12-16 |
|---|---|---|---|
| `qa` | Every allocation is the storage of a tensor that its operator, or an operator enclosing it, returns | 0 unexplained | 7.33 M allocations, 31 ops: 0 unexplained |
| `qsim` | The replica of the engine's Meta allocator (512 alignment, best-fit graph-pool slots) reproduces each trace's peak and pool | equal to the byte on every trace | 420 of 420 |
| `qdet` | The same stage at the same sizes gives the same trace | identical within one card model | 61 of 86 pairs identical; all 25 differences are 5080 vs 5090 |
| `qb` | Within one structure seen at 4 or more sizes, every dimension of every allocated tensor is a formula in §5.1's language | everything fits except library workspaces (§5.5: the allocations under a trace's `fb::workspace` record) | 100% for SDXL denoise, H3 DiT, LTX DiT/connect/VAE, H3 audio, MOSS VAE/text (Q-B); tiled decodes not yet measurable |
| `qc` | Leave one size out: fit on the other sizes, predict the held-out size, replay the allocator, compare peak AND pool (zero tolerance). Groups by card; groups under 5 sizes and empty traces are not judged, 5-7 sizes are printed "indicative". Library workspaces (under an `fb::workspace` record) are taken from the trace and counted; a trace from before that record warns. `--why` lists mispredicted allocations | never under, at most 32 MiB over, at 8 or more sizes | to the byte on peak and pool: SDXL denoise 12 of 12, H3 DiT fl2va 11 of 11 (ref2va 7 of 8, the 8th +10.4 MiB), LTX DiT 1,568 of 1,568 |
| `qfix` | Exact loop skipping: the allocator state settles after 1-3 passes, and skipping the rest gives the same peak and pool | 0 "SKIP CHANGED THE RESULT" | 0 failures on every op; prints the share of events still replayed |
| `qd`, `ql` | Earlier loop reports | (superseded by `qfix`: `ql`'s two-pass column cut passes by age and is invalid) | |

Evaluation time: the engine measures it (Remaining work 2): `curl http://<burrow>:15888/plan` gives each
op's template answers (`answered`: count, p50, p99, max in ms) and the evaluations that found no variant
(`unanswered`). The bar is 2 ms at p99 (§12). (evalbench.cpp, the earlier synthetic-formula bound, is
deleted; its table above is history.)

Other tools: `analyse.py` (live answers while a run is going), `report.py` (code paths per op from the
daemon's `[plan-structure]` lines), `diff.py` and `converge.py`/`converge.sh` (where two traces split, and
whether the split is local).

**What the fit needs as symbols:** the family's real inputs as `spec()` declares them (§7): each prompt's
token count, each reference's grid, frames, steps. `symbols_of` takes the job's width, height, frames and
steps, every integer in the trace header, and every integer in the shapes entering the trace's first 24
operators, kept in position (duplicates kept: dropping a square grid's equal second side shifted every later
symbol at some sizes only). A header can hide a symbol: MOSS packs the positive and negative prompts into one
text tensor, so neither prompt's own length appears; H3's DiT header shows only the text, and its row count
appears first in the operators' inputs. When a value fails to fit, first check by hand whether a real input
is missing before concluding the formula does not exist.

**The fit can be fooled, so the tool is evidence, not proof:** more candidate symbols with few sizes let a
wrong formula fit the training sizes (H3 audio decode, 5 sizes: exact, then 146 MiB under once the symbols
were widened). A `qc` verdict needs 8 or more sizes (the tool labels fewer "indicative"), and any "under" is
examined by hand (`--why`). The design
itself never fits: its formulas come from the operator rules, checked by R1-R4.

**What the fit needs from the job set:** two sizes fit too many formulas, so `qc` needs **at least 8 sizes**
per model and op. Rounding is only visible at sizes that separate it: include sizes whose latents are **not
multiples of 8** (in pixels, not multiples of 64), or a ceiling and a floor division give the same numbers and
the fit may pick the wrong one. With 8 sizes all multiples of 64, SDXL's 1000x1304 was predicted 27 MiB under;
with 4 such sizes added, it was predicted to the byte.

### 13.3 Adding a new model family

**In the code** (§5 and §6):
1. The family's model code reads sizes only through `Dim` (S1). A raw `Tensor::size` in a model file fails the
   build. A size used only as an operator's scalar argument or a tensor's contents (RoPE coordinates,
   frequencies, timestep tables, scales) is read with `Dim::scalar()`, which records no guard. Every other
   read records its guard.
2. Every operator it calls has a shape rule in §6, checked by the differential unit tool. An operator with no
   rule sends the family's keys to the exact tier.
3. Library operators (kernels, cuBLASLt, attention, NVFP4, convolution) record an operator use, and their
   allocations come from the operator prepared for the evaluated geometry (§5.5). Never write a formula for a
   library workspace.
4. Every branch on a size is a condition the analyzer holds: a comparison, a modular fact, or a loop count
   (Q-E). **Any shape decision made in floating point** (a `log`, `sqrt`, `round` or occupancy ratio that
   chooses a shape) cannot be a formula: rewrite it in integer arithmetic, or the family's keys go to the
   exact tier, as Veda's do.
5. `spec()` declares its symbols with bounds and moduli, and its structure fields (§7). Add its row to §7.

**In the job set** (add to `make_set.py`'s output, or a set like `coverage.jsonl`):
- at least 8 sizes per op, from the smallest prod size to the largest, both orientations, including sizes
  whose latents are not multiples of 8, and every size the family snaps to (multiples of 16, of 32 and so on);
- every weight format it ships in (bf16, fp8, NVFP4, int8 and so on);
- every setting that changes which code runs: prompt length (chunks), negative prompt, CFG 1, LoRA, cache
  interval, img2img or reference inputs, hires; for video, each length class and the largest prod shape;
- run on both card models (the trace differs per card model; each must pass on its own).

**Then** capture traces (13.1) and run, for the family's ops: `qa` (0 unexplained), `qsim` (every trace exact),
`qdet` (identical within a card model), `qb` (everything but workspaces fits), `qc` (never under, at most 32
MiB over, on every held-out size, at 8 or more sizes), `qfix` (0 failures), and GET /plan after the family's
jobs (every op's `answered` p99 under 2 ms, §12).
Record each result in "Open questions" when it is measured. An op that fails any of them stays on the exact
tier until the failure is understood and fixed.

## Sources

E23 (static offset planning, 12-19):
- Pisarchyk & Lee, "Efficient Memory Management for Deep Neural Net Inference", arXiv:2001.03288 (2020): https://arxiv.org/abs/2001.03288
- "Futureproof Static Memory Planning" (idealloc), arXiv:2504.04874 (2025): https://arxiv.org/pdf/2504.04874
- MiniMalloc: A Lightweight Memory Allocator for Hardware-Accelerated Machine Learning, ASPLOS 2023: https://dl.acm.org/doi/pdf/10.1145/3623278.3624752
- TelaMalloc: Efficient On-Chip Memory Allocation for Production Machine Learning Accelerators (2022): https://www.researchgate.net/publication/366487683_TelaMalloc_Efficient_On-Chip_Memory_Allocation_for_Production_Machine_Learning_Accelerators
- "Memory Planning for Deep Neural Networks", University of Chicago, arXiv:2203.00448: https://arxiv.org/pdf/2203.00448
- DATE 2026 paper adopting idealloc: https://past.date-conference.com/proceedings-archive/2026/DATA/8009.pdf
- Hendren, Gao, Altman, Mukerji, A Register Allocation Framework Based on Hierarchical Cyclic Interval Graphs,
  CC 1992 (LNCS 641): https://link.springer.com/doi/10.1007/3-540-55984-1_17 ; Mukerji, M.Sc. thesis, McGill
  1994: https://escholarship.mcgill.ca/downloads/cv43nz37n
- Lam, Software Pipelining: An Effective Scheduling Technique for VLIW Machines, PLDI 1988 (modulo variable
  expansion): https://fg-kastens.cs.uni-paderborn.de/lehre/pgrekonf/seminar/Lam1988.pdf
- Rau, Iterative Modulo Scheduling, MICRO 1994: https://dx.doi.org/10.1145/192724.192731
- Rau, Schlansker, Tirumalai, Code Generation Schema for Modulo Scheduled Loops, MICRO-25 1992, pp. 158-169
  (prologue, kernel, epilogue; decision 10c): https://researchr.org/publication/RauST92
- Safe Optimized Static Memory Allocation for Parallel Deep Learning, MLSys 2023:
  https://proceedings.mlsys.org/paper_files/paper/2023/file/676d8419c61f299feb88c28b40edd3b1-Paper-mlsys2023.pdf
- XLA buffer assignment (whole-module liveness and offsets): https://openxla.org/xla/architecture ;
  TFLite arena planner (every subgraph tensor): https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/arena_planner.cc
1. PyTorch dynamic shapes (ShapeEnv, guards, ValueRanges, 0/1 specialisation):
   https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html
2. TVM Relax: Composable Abstractions for End-to-End Dynamic Machine Learning (2023): https://arxiv.org/abs/2311.02103
3. SoD2: Statically Optimizing Dynamic Deep Neural Network Execution (ASPLOS 2024): https://arxiv.org/abs/2403.00176
4. BladeDISC++: Memory Optimizations Based On Symbolic Shape (2024): https://arxiv.org/abs/2412.16985
5. DART: Directed Automated Random Testing (PLDI 2005): https://web.eecs.umich.edu/~weimerw/590/reading/p213-godefroid.pdf
6. PyTorch 0/1 specialisation: https://docs.pytorch.org/docs/main/compile/dynamic_shapes_zero_one_specialization.html
7. TVM arith Analyzer: https://tvm.apache.org/docs/reference/api/doxygen/analyzer_8h_source.html
8. Pnueli, Siegel, Singerman, Translation Validation (TACAS 1998): https://doi.org/10.1007/BFb0054170
9. PyTorch control-flow operators: https://docs.pytorch.org/docs/main/higher_order_ops/index.html
10. Tempo (2025): https://arxiv.org/abs/2501.05408
11. Gal and Franz, Incremental Dynamic Code Generation with Trace Trees (UC Irvine, 2006):
    https://static.aminer.org/pdf/PDF/000/286/022/profile_driven_generation_of_trace_samples.pdf
12. Gal et al., Trace-based Just-in-Time Type Specialization for Dynamic Languages (PLDI 2009):
    https://doi.org/10.1145/1542476.1542528
13. PyTorch recompilation limits:
    https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.recompilation.html
14. Hölzle, Chambers, Ungar, Polymorphic Inline Caches (ECOOP 1991): https://doi.org/10.1007/BFb0057013 ,
    https://jnamaral.github.io/CDOL/papers/HolzleECOOP91.pdf
15. xMem (2025): https://arxiv.org/abs/2510.21048
16. VeritasEst (2025): https://arxiv.org/abs/2504.03887
17. Xema: Efficient Diffusion Serving through Fine-Grained Memory Management and Auto-Configuration (2026):
    https://arxiv.org/abs/2607.11136
18. GPU Memory and Utilization Estimation for Training-Aware Resource Management (2026):
    https://arxiv.org/abs/2602.17817
19. Tiled decoding elsewhere (no memory model): https://docs.comfy.org/built-in-nodes/VAEDecodeTiled ,
    https://huggingface.co/docs/diffusers/optimization/memory
20. Nimble (MLSys 2021), the upper-bound approach not used:
    https://proceedings.mlsys.org/paper_files/paper/2021/file/5b47430e24a5a1f9fe21f0e8eb814131-Paper.pdf
21. LibTorch 2.13.0 sources at its build commit cf30153c (A1/A2): aten/src/ATen/native/Linear.cpp (linear,
    _flatten_nd_linear), LinearAlgebra.cpp (should_fold, _matmul_impl), TensorShape.cpp (reshape_symint),
    and ATen/TensorSubclassLikeUtils.h (kTensorSubclassLike includes MetaBit):
    https://github.com/pytorch/pytorch/tree/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native
22. CrossRefFakeMode, fake vs real metadata cross-checking: torch/_subclasses/fake_utils.py
    (https://sources.debian.org/src/pytorch/2.6.0%2Bdfsg-9/torch/_subclasses/fake_utils.py); fake tensor
    docs on Meta not modelling devices: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_fake_tensor.html
23. Meta vs device strides for convolution: https://github.com/reflopai/reflop/issues/123 ; FakeTensor
    memory estimation underestimates: https://arxiv.org/html/2602.17817v2 ;
    https://dev-discuss.pytorch.org/t/how-to-measure-memory-usage-from-your-model-without-running-it/2024
24. Tiled upscaling practice (D7): chaiNNer v0.14.0 release notes (auto tile pre-estimated from VRAM),
    https://newreleases.io/project/github/chaiNNer-org/chaiNNer/release/v0.14.0 ; chaiNNer auto_split
    (issue 2715), https://www.github.com/chaiNNer-org/chaiNNer/issues/2715 ; recursive quadrant split with
    overlap, https://huggingface.co/spaces/Deddy/Free_Image_Restoration/blob/main/utils/dataops.py
25. PyTorch ShapeEnv._compute_symbolic_stride (B8/B9: strides as formulas of sizes, or fresh symbols); Tensor.to
    preserve_format semantics (dense layouts keep their strides), https://pytorch.org/docs/stable/tensor_attributes.html#torch-memory-format ;
    https://github.com/pytorch/pytorch/blob/main/torch/fx/experimental/symbolic_shapes.py ; symbolic sizes
    and strides in torch.compile, https://calwoo.github.io/notes/concepts/pytorch-internals/torch-compile/symbolic-shapes/
