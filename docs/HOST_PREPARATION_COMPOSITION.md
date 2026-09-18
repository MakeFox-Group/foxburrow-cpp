# Host preparation composition

Source design following a8e23163. This document records unfinished work, not
validation of the governing admission law.

The current source-batch promise ends before derived work. The SDXL derived
promise starts after clean checkpoint, LoRA, and external VAE acquisition.
Neither boundary is sufficient: a retry can reconstruct prerequisites that
consume capacity needed by the next producer. Releasing partial job holds avoids
permanent pinning, but does not make repeated preparation useful progress.

## Replacement boundary

A preparation recipe must be metadata-only and cover all prerequisites and
outputs of one executable stage. A snapshot resolves current pool entries and
shared allocation identities, retains exact warm owners while quoting, and
calculates the missing sequential peak. The scheduler and executor must use the
same recipe snapshot function. A missing derived key never independently makes
an otherwise infeasible recipe eligible.

For each sequential producer expose its exact final additional physical bytes
and its temporary peak including that producer's destination. If earlier
producers leave P bytes live and the next producer needs peak Q, the composite
peak is max(previous peak, P + Q). Increment P only by new physical destinations;
aliases and already resident slabs remain charged once by the domain. Current
warm handles protect quoted storage from eviction. No snapshot owner escapes
into a deferred predicate; only verified source identities and representation
metadata do.

One ModelPool::Transaction reserves the composite peak before payload reads.
Ordinary preparations split its credit; temporary retirement returns credit to
the nearest active promise. The recipe executes producers in its declared order
and publishes the complete stage result only after all succeed. Exceptions
release partial owners before the promise ends. A failed admission stores the
whole metadata recipe and ticket; scheduler retry invokes the same snapshot,
including current source and output publication state.

## Generic source and Anima integration

Refactor ModelSource::prepare_batch's current private snapshot into a retained
metadata recipe rather than adding a second capacity ledger. The existing
source deduplication by verified content plus selection remains authoritative.
A caller contributes derived producers before admission and executes them while
the same transaction remains active. Remove the post-source extra-byte retry
wrapper once this boundary covers its producer.

Anima DiT source layout is available from the safetensors header. Its prefix is
model.diffusion_model.; floating tensors use the requested family dtype. The
public host bake planner accepts contiguous metadata tensors and yields exact
LoRA destination/worker scratch. Extract the prepared DiT key and plan before
source loading; credit an exact warm PreparedAnimaWeights owner immediately.

Anima text factors need their planner extracted from prepare_lora_factors. Its
plan contains final host factor layouts, device bytes, simultaneous worker peak,
and exact cache key. Target shapes and NVFP4 packed-column expansion come from
the text header. Separate metadata clean-weight callbacks from physical callbacks
so the metadata recipe never captures source tensors. FP8/NVFP4 scales influence
values, not storage shapes, and must still be read and verified for execution.

## SDXL source boundary

Resolve registry file identities and tensor headers before any full master read.
Expose the checkpoint loader's current component-sharing snapshot and bounded
read-window plan to the recipe. The recipe must credit warm baked checkpoints
before requiring a clean checkpoint, and must price only missing component slabs.
Its producer runs the same plan used for the quote rather than independently
choosing a larger read fan-out after reservation. Pending peer producers defer
until publication unless their retained allocation ownership is explicitly part
of the snapshot; they cannot be guessed as free storage.

LoRA planning is not purely shape-only today. Reconstruction reads .alpha and
.on_input scalar tensors through item<float>(); replacing these with metadata
tensors is invalid. Read those bounded scalar facts under physical funding,
verify the file version, and retain their ownership in the metadata recipe.
Matrix tensors remain metadata views during reconstruction tracing. Existing
resolved stack signatures use tensor-content hashes, so a metadata-only recipe
must obtain the identical verified content identity or replace both planning and
execution identity together. It must not silently substitute a different key on
one side of the cache.

The selected source provider must expose final retained storage and its bounded
working-window peak before payload reads. A full-master provider and a bounded
provider are two representations inside this recipe, not independent admission
policies. Masters larger than the host domain require the bounded provider;
reducing a read window cannot make an oversized final destination fit.

## Required workload evidence

Use real LoRA/checkpoint/VAE combinations and a finite INI host budget where
individual prerequisites fit but the original compound peak does not. Verify
complete outputs, bounded forward progress, no repeated prerequisite reload
cycle, stable domain pending accounting after failures/cancellation, warm exact
output reuse, and real simultaneous preparations. Large-domain success alone
cannot validate this boundary.

## Anima implementation follow-up

Source implementation after build8; not yet compiled or exercised:

- Generic source recipes accept ordered derived output identity/destination/peak
  descriptors. Their snapshots hold exact warm outputs and selected source
  owners, price missing source storage plus sequential derived peaks, and keep
  one promise active through the synchronous derived continuation.
- Anima text-factor layout planning is separated from reconstruction. Plans keep
  immutable identity/row layout and strip clean-weight callbacks/allocation
  handles; execution supplies and verifies the physical targets. Metadata targets
  come from the text header, including packed NVFP4 dimensions and FP8 scale
  layouts. LoRA scalar values remain those of already resolved LoRA masters.
- Anima DiT baking now plans from the source header before payload acquisition.
  An exact warm derived DiT satisfies its raw-source prerequisite. The full
  metadata recipe is re-quoted on deferral; the former post-source Anima
  additional-byte retry wrapper is removed.
- Initial LoRA-master acquisition still precedes this stage recipe. SDXL's
  initial source boundary, LTX post-source derivations, generic raw/converted
  duplication, and oversized final masters remain unfinished. Runtime proof
  under finite host pressure is still required.

## LTX text implementation follow-up

Source implementation after build8; not yet compiled or exercised:

LTX now obtains token/layout metadata from the selected embedded tokenizer
before acquiring full Gemma/projection sources. The small tokenizer source is
ordinarily funded and its temporary handles are released when planning returns.
A verified source-plus-prompt key identifies an immutable pooled gather result;
its exact embedding/mask slab is included in the complete source recipe peak.
Physical gathering uses that plan inside the existing transaction, and returned
inputs alias the pool owner so stage consumers preserve both cache and allocation
ownership. Warm exact gathers receive output credit. The old post-source gather
allocation path is removed.

This does not account all tokenizer container memory or generic CPU image decode
scratch. LTX image preparation still allocates decode/resize tensors outside a
complete host recipe; that path remains an explicit gap. Small tokenizer metadata
preflight is separate from the large source-plus-gather transaction. Real text
work under finite pressure, warm reuse, and cancellation still need validation.
