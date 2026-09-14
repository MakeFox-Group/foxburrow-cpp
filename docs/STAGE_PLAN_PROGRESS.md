# Stage resource planning progress

Current changes are unbuilt and untested. No completed checklist item or
production readiness is claimed here.

Implemented source changes:

- Added a typed stage plan splitting durable weights, streaming rings, graph
  storage, retained inputs, destination copies, outputs, activation storage,
  library workspace, transient loading and external allocations. Checked byte
  arithmetic applies to totals and repeated H2D across the actual forward count.
- Added committed-plan publication on Stage and an execution scope carrying
  that selection to loaders and tilers. Component retention is per alternative;
  a streamed alternative must not pin a full resident model it will replace.
- Added cost comparison using current residency, topology/observed link rates,
  retention demand and a Pareto search for the least costly sufficient eviction
  subset. This score remains advisory until the allocator commits capacity.
- Removed scheduler's second per-family pixel/weight-constant fit gate. Explicit
  output-edge policy and declared resource capacity remain. Model restrictions
  now apply to every stage, including non-atomic stages with no component keys.
- Added a CPU host-preparation root to every Z-Image, Flux2, Anima, LTX and H3
  DAG. All of their GPU stages depend on the published immutable bundle. Each
  stage receives the prepared source snapshots and resolved LoRA owners;
  historical stage diagnostics retain only weak preparation ownership.

Required continuation:

- Migrate every stage from the incomplete scalar declaration to named resource
  fields and remove the scalar API. The temporary default is explicitly
  incomplete; it is not an exact layout or a production acceptance claim.
- Complete representation-aware metadata from the actual loader rules. Raw file
  bytes are insufficient for quantized, dequantized, promoted or LoRA variants.
- Make streaming and tiling consume the committed selection. Remove the old
  70-percent scratch rule, family-specific eviction exclusions, forced tile
  caps, hidden auxiliary placement and OOM-driven tile-selection loops.
- Size graph static buffers/private pools and variable library workspaces before
  dispatch, and integrate exact retained allocation generations in the allocator.
- Build and drive the real production-shaped daemon workload only after the
  coordinated implementation batch is substantially complete.


Current source tranche (not built or workload-validated):

- Resource-plan leaves receive the immutable input snapshot. Input destination
  is explicit per stage; CPU consumers do not acquire fictional GPU copies.
- Eleven data/preparation leaves now declare their storage from tensor shape,
  element type and simultaneous pointwise buffers. Variation noise queries and
  executes the same installed native fp32 reduction configuration.
- Removed the independent VAE heuristic selector. VAE execution consumes the
  committed tile geometry and batch. SDXL VAE helpers no longer choose a second
  GPU, retry after OOM by silently shrinking tiles, or add another workspace
  ceiling to the committed declaration.
- Hires SDXL VAE encoding now directly encodes its supplied image. It no longer
  enters the generation body and conditionally reloads text encoders.
- Metadata interfaces carry selected convolution, attention and NVFP4 library
  algorithms. Full neural-family liveness and transformed-device-layout
  enumeration remain incomplete and therefore cannot yet admit production work.

Latest source tranche (2026-09-14, still unbuilt and untested):

- SDXL VAE leaves now enumerate full-frame and tile/batch alternatives using
  prepared weight shapes, shape-only eager ownership replay, and retained
  native convolution/attention algorithm descriptors. Their geometry metadata
  is cached per stage/device/content/effective settings; residency and allocator
  projection remain current at selection and commitment.
- Shared metadata liveness now charges the allocator's per-tensor alignment.
  Actual cross-device input copies receive the same alignment. Exact existing
  input storage continues to be retained independently without guessed credit.
- Streaming callbacks now require named prepared layout descriptors and run
  inside the same bounded ring brackets as ordinary module streaming. Both
  paths consume the committed lookahead depth, fence compute before reuse,
  and reject missing rings instead of falling back to unbounded allocations.
  Removed the extra H3 block-zero upload previously used to guess its layout.
- SDXL CPU preparation now publishes image/mask/crop data and exact CLIP chunks
  for every distinct base, hires, scheduled, composable and regional prompt.
  Text encoding produces their immutable CPU conditioning once. Denoise reads
  those tensors and pads with the prepared empty conditioning; it no longer
  loads CLIP or re-encodes advanced/regional prompts on its selected GPU.
- SDXL VAE/text validation uses a single nonfinite first-index flag instead of
  full masks or diagnostic reruns. UNet residency and preparation now agree on
  the actual dtype-qualified master identity.

Remaining critical implementation includes SDXL text/UNet resource replay,
separate init-image VAE execution, H3 representations/operator replay, and LTX
resource declarations. LTX is now a separate coordinated implementation scope.
The new paths have not been compiled or exercised; no production claim follows
from this source-only progress.

2026-09-14 integration checkpoint:
- Removed the obsolete Job/Stage scalar memory-estimate API and all leaf overrides.
  A leaf without executable resource alternatives is deferred explicitly.
- SDXL UNet alternatives now run the actual denoise pipeline and sampler on Meta
  tensors, including conditioning, CFG, DeepCache, inpaint and hires ownership.
  Native attention/convolution/reduction declarations are retained with the plan.
- SDXL LoRA stacks use the funded shared CPU bake. The old GPU-bake selection,
  pending stack state and mutable CLIP/UNet factor paths were removed.
- FP8 UNet weights are prepared once into a funded immutable CPU artifact, keyed
  by source and quantization policy. Device representation also includes activation
  policy. Loading preserves each tensor's actual dtype and uses one exact layout.
- Native LayerNorm/GroupNorm Meta paths account for the installed kernel's
  statistics and scratch. Typed reductions cover FP16/BF16/FP32 and FP64 inpaint.
- Removed SDXL diagnostic weight hashing from component acquisition. Pinned
  storage generations and writer/reader fences govern storage safety.
- Source validation remains in progress. The accumulated daemon build is running;
  no production-shaped workload has passed this source tranche yet.
- SDXL block streaming remains a gap. Resident and attention-tile alternatives
  exist; this checkpoint does not close the production acceptance gates.
