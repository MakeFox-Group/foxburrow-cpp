# Host preparation replacement

Source checkpoint, 2026-09-13. No build or workload has run for this batch.

Implemented in source:

- Host reservations and publication now check the actual surviving ledger
  under the admission mutex after bounded eviction. Unresolved capacity raises
  a typed result containing pool, requested bytes, retained bytes and limit;
  it never authorizes an over-budget allocation.
- CPU preparation releases its execution permit on this result. The scheduler
  retains the stage as ready and probes current host ownership before retrying;
  it does not repeat reads or eviction while the pool cannot admit the bytes.
- Generic generation resolves registry/hash waits, LoRAs, frozen source versions
  and the bundle on CPU. Physical full-file sources are pooled and shared, with
  allocation leases attached before reading. GPU ModelSource reads require the
  prepared source and perform no disk operation. Generic DAG publication is
  being integrated separately in stage_decomposers.cpp.
- Source capture takes physical views for both pinned and pageable storage.
  Losing page locking no longer causes an additional whole-file master copy.
  Allocation visitors identify the source slab itself, including its original
  funding ledger.
- Converted source tensors use funded destination storage and same-dtype calls
  return source views. A bulk conversion operation allocates one exact aligned
  slab for the requested key/dtype pairs. Z-Image/Flux2 DiT conversions and H3
  fp32 conditioning/rotary metadata are prepared before GPU execution.
- LoRA file reads reserve their exact validated source layout and share it with
  the immutable master instead of allocating another copy.
- Module capture funds the exact aligned destination layout before D2H and
  copies directly into its final host slab. Generic components, standalone VAE
  and SDXL promoted UNet captures use the pool allocator. SDXL FP8 disk-cache
  reads moved into CPU preparation, preserve source ownership and are checked
  for identity before allocating their data section.

Still required before checklist 05/06/07 can be closed:

- Full source preparation still requires the selected family's sources to fit
  the host policy. Implement component/range preparation and bounded streamed
  source windows for intrinsically oversized sources, with progress under active
  competing jobs; deferral alone cannot satisfy arbitrary host geometry.
- Complete cross-pool single-flight ownership. Same-pool source preparation is
  single-flight; the weak cross-pool reattachment index still has a concurrent
  first-producer race for the same bytes requested through different pools.
- Remove remaining generic module-shape capture and CPU transforms from GPU
  lanes, including library/module-specific parameter transformations and helper
  assets (VDN, VLM, Qwen shards, taggers, upscalers and background removal).
- Replace the SDXL CPU LoRA bake's clean-checkpoint estimate with the actual
  selected touched destinations and simultaneous factor/reconstruction workspace
  plan. Ordinary tensor temporaries in that math are not all funded yet.
- Review source/host retention through job cancellation, producer failures and
  pipeline closure captures. Confirm every direct Safetensors full reader has a
  declared preparation owner and every conversion is prepared before execution.
- Integrate exact prompt token counts with resource planning, and verify all
  source ABI changes in the accumulated build checkpoint after implementation.

No checklist item is marked complete by this source checkpoint.
