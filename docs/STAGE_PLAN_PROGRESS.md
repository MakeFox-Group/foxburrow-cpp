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
