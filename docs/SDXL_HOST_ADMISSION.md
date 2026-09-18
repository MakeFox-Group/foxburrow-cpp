# SDXL compound host admission

FP8 expression storage now has an explicit funded backing slab. The metadata
plan counts aligned cumulative allocations for one unchanged quantization
expression, including CPU scalar wrappers; the maximum becomes reusable scratch
inside the compound promise. Outputs are copied into final immutable storage
before a new expression can reuse that backing. Live tensor owners or an active
scope prevent reuse. This removes the previous numerical-only scratch claim.
This source change still requires consolidated build and workload validation.
It does not yet enable bounded FP8 or LoRA transformation providers.

Status: implemented and independently source-reviewed; awaiting the consolidated
build and real daemon acceptance workloads. This document does not claim a
passing low-memory LoRA or FP8 workload.

One shared `ModelSource::prepare_batch` recipe now encloses the complete SDXL
preparation: selected external VAE sources/conversions, LoRA masters, checkpoint
component slabs and read windows, bake destinations/scratch, embedded VAE
conversion, FP8 preparation, and optional funded UNet block windows. Existing
loaders remain the only payload producers. Their ordinary reservations split
the outer transaction's credit instead of obtaining a second capacity promise.

Registry resolution occurs once and source versions remain verified. Metadata
planning constructs shape-only checkpoint and LoRA tensors. LoRA scalar controls
(`alpha` and `on_input`) use a small separately funded selected-file slab; those
physical tensors are released before full compound admission. The bake and FP8
plans are reused during execution, avoiding duplicate metadata replay.

The admission-only recipe key is never published as a model. Real checkpoint,
LoRA, bake, and FP8 keys retain their exact content identities. Every reservation
and deferred readiness check takes a fresh quote: warm masters and ready shared
component slabs reduce missing bytes only while a temporary strong hold protects
their physical storage. Deferred predicates capture metadata and reacquire those
holds; they do not pin an unsuccessful attempt's source masters indefinitely.

Read scratch is bounded by the largest distinct conversion windows that the
configured workers could use. This remains valid when a peer publishes another
component and changes the executing loader's work assignment. Admission may
reduce read fan-out, then conversion-window size, before any full payload read.
The loader honors the chosen bounds. No admission alternative is retried once
its continuation has begun.

Plain SDXL chooses the existing shared bounded UNet provider when the complete
minimum source-plus-derived working set exceeds the physical host-domain limit,
including conditioning, VAE sources/conversion, and the minimum read window.
Previously only the UNet alone triggered that choice. Provider slots can reduce
from two to one and then to the minimum conversion window under pressure.
Precision, payload semantics, and device representations remain unchanged.

LoRA jobs now have one root bake-preparation stage. The separate preliminary
clean-load stage was removed from their DAG. Disk reads still acquire the shared
loader gate, while CPU bake concurrency remains controlled by the bake queue.
Plain jobs retain their root load-preparation stage. Downstream work begins only
after final prepared ownership and identity are published.

Outstanding proof: cold/warm LoRA recipes with external and embedded VAE,
FP8 on/off, cancellation and deferred admission, and bounded plain workloads
where the full UNet alone fits but the combined prerequisites do not. Paged
LoRA/FP8 transformations remain outside this batch; configurations whose minimum
full transformed masters cannot fit still need that separate representation work.
