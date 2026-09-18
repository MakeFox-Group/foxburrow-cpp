# Image host preparation

Implementation design, not a completed admission guarantee. The active LTX CPU
image path and shared PNG/JPEG decoder still need this work.

## Current uncovered allocations

image_io.cpp calls stb_image with ordinary malloc/realloc, allocates a second
Torch image, copies decoded pixels, then frees the first image. RGB normalization
may add another contiguous copy. LTX crops, converts to FP32, runs bilinear
interpolation, clamps/rounds, converts to uint8, optionally resizes with Lanczos,
then normalizes and converts to final contiguous BF16. Decoder and resize native
scratch plus Torch intermediates currently have no complete host promise.

Several Anima image/mask execution methods still decode inside pipeline execution.
Those callers must move to CPU preparation before GPU admission. Merely inserting
a host-capacity exception into their GPU lane is not a complete repair.

## Exact native decoder plan

Expose immutable image source identity, source geometry/bit depth/channel layout,
output geometry/channel layout, final output allocation, and an ordered native
allocation lifetime schedule. This is a source-specific plan, not a pixel-count
multiplier. Reserve its maximum simultaneous physical bytes before decoder
payload allocation; keep codec scratch separate from later Torch preprocessing.

JPEG's schedule follows the bundled stb implementation: decoder struct; each
component's MCU-aligned sample plane (including alignment padding); progressive
coefficient planes when present; resampling line buffers; and converted output
including stb's extra trailing byte. Sampling factors and SOF mode come from
validated markers. CMYK and grayscale change output channels and line count.
Malformed marker arithmetic must fail before reserve/allocation.

PNG's schedule includes the actual IDAT concatenation capacity growth, inflated
buffer capacity growth, raw/filter buffers, Adam7 final and per-pass storage,
palette expansion, requested channel conversion, and 16-to-8-bit conversion.
IHDR dimensions alone are insufficient. The bundled decoder accepts extra
inflated bytes beyond the expected scanlines, and therefore can grow much more
than a dimensions-only estimate. Preflight must count DEFLATE output length
using literal/length/distance symbols without constructing its output buffer.
Distance validation uses the produced length; dynamic Huffman tables use bounded
metadata storage. All IDAT fragment boundaries and inflater doubling capacities
must follow the actual decoder. This adds an entropy scan, not a second pixel
image or an unbounded temporary output.

Native allocator hooks allocate only from declared claims. Reallocation prices
both old and new storage until copying completes. Unexpected requests fail
closed after the C decoder has cleaned up: throwing through stb's raw-pointer
frames would leak existing allocations. The result adopts its actual output
slab into a Torch tensor deleter; no duplicate decoded image is necessary.

## Preprocessing composition

Replay the exact RGB/crop/bilinear/normalization graph on metadata tensors to
compute Torch storage lifetimes from source and target geometry. Native Lanczos
scratch needs its own exact allocation-size query; do not treat that C library
as visible to a Torch metadata trace. Final output is copied directly into a
funded slab and remains charged through stage-bus and H2D consumers.

A CPU image recipe combines decoder peak, live decoded image plus preprocessing
peak, and final persistent output. It executes before acquiring unnecessary
model source masters. Its immutable plan can then join the same source/derived
recipe used for text preparation. Image data and final outputs must never be
captured by a deferred feasibility predicate as unlisted physical ownership.

## Scope and proof

Start with shared PNG/JPEG planning and the existing LTX CPU preparation caller.
Other accepted image formats, native codec parser metadata, upload-buffer
ownership, and Anima pipeline image/mask migration remain explicit follow-ups.
No format should silently use an uncharged allocation fallback. Validate real
PNG/JPEG uploads including grayscale, alpha, 16-bit PNG, palette, Adam7,
progressive JPEG and CMYK, plus resize/crop and cancellation under finite host
pressure. An exact native allocation-plan mismatch is a failure, even when the
machine has enough unused RAM to finish.

## Source implementation, 2026-09-17 follow-up (not runtime proof)

PNG/JPEG now have explicit decoder plans. PNG counts inflated output symbols
through a fixed-size IDAT reader and canonical Huffman tables; no concatenated
compressed copy or inflated image is created by planning. JPEG uses the bundled
header parser on the stack and prices MCU planes, progressive coefficients,
resampling rows and output. Hooks split physical claims, enforce the plan, and
preserve the first allocator failure until native cleanup finishes. The decoded
output directly owns its slab; ordinary shared decoder callers also no longer
copy an entire native image into a second tensor.

Native Lanczos planning invokes the bundled sampler layout calculation with a
query allocator that returns before allocating or touching pixels. LTX replays
the real preprocessing expressions on Meta with the host allocator's 256-byte
alignment. The physical CPU tensor allocator splits the same host transaction
and tensor deleters retain slab claims after scopes and models disappear. A
shared preparation thread scope controls only the current OpenMP/MKL task, so
ATen allocations cannot escape its thread-local funded scope. It also selects
the RGB bilinear implementation without private index/weight tensor arrays.
This replaces the former private bake-worker thread guard. ATen lazy thread
initialization completes before the local limit is installed.

LTX image output participates in the same source-plus-derived recipe as its
VAE source. A metadata-only whole-recipe predicate prices the complete cold
source and image peak, or protects the actual warm output. The synchronous
publisher cannot escape into deferred predicates. Successful images remain
owned by their pooled model and stage bus until asynchronous consumers finish.

Remaining blockers: no consolidated build or real image workload has proved
these changes; PNG/JPEG variants and finite-pressure cancellation are still
required. Other previously accepted stb formats do not yet have funded plans;
LTX reports that unsupported planning explicitly, so equivalent format support
is still a release blocker. Other families still use ordinary decode and need
CPU-stage migration. Encoded upload ownership, tokenizer/codec C++ metadata,
oversized final image/output windowing and native allocations outside the
selected operators remain unfinished. Raw CPU allocation within a funded scope
is rejected by ATen's non-simple-context check; ordinary raw callers retain
the original allocator/deleter path. Supporting funded raw consumers requires
an explicit ownership mechanism before adding such operators to this scope.
