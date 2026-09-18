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

## Next batch: Anima image and mask inputs

Read-only design, not implementation. All nine raw decode call sites in
anima_pipeline.cpp must disappear from GPU methods and Meta GPU replay together:
init_latent, inpaint_encode, enhance source/encode and VAE paste-back currently
repeat image/mask decoding and reconstruct the crop box independently.

The existing CPU storage stage will publish an immutable, geometry-keyed
PreparedAnimaImage owned by PreparedHostStorage. The per-stage request copy will
carry its typed pointer; GPU methods will only transfer its declared RGB/mask
inputs and use its stored crop box. Plain image encoding needs cropped/resized
RGB; enhance-source needs native-size RGB; full-res paste-back needs resized
original RGB plus uncropped repaint mask. GPU mask feathering/fill/latent
interpolation can continue as GPU work already represented in operator replay;
only CPU decode/resize/normalization and crop-box derivation move.

The data-dependent crop box requires two bounded CPU phases. First, a mask
metadata preparation computes the box under a declared decoder/resize/feather
promise and publishes only immutable coordinates keyed by source bytes and mask
settings. Its payload temporaries are released before the whole source-plus-
image recipe may defer. The second recipe can then quote exact crop dimensions,
all selected source masters, decoder peaks, native resize storage and final
prepared tensors. Deferred predicates retain coordinates and layouts, never
unlisted decoded images or partial source masters. The second phase may reuse a
resident decoded mask with ordinary physical-owner credit; absence must remain
admissible from its complete cold recipe.

Do not blindly put current mask_feather under a Meta trace: CPU conv2d can own
native oneDNN/MKL workspace absent from that trace, and crop_region uses
value-dependent nonzero/item. Provide an explicitly planned shared CPU mask
feather implementation (same Gaussian/radius/downsample/reflection rules), or
query and bind exact CPU library workspace before executing it. A bounded CPU
scan can obtain the bounding box without nonzero's variable-size allocations.
These are implementation prerequisites, not proof that current Anima image
preparation already meets the law.

## Anima source implementation follow-up

The two CPU phases above are now wired in source. Anima's GPU pipeline has no
remaining raw image decoder calls. Shared ImagePreparationGraph prices decoder
slab padding and native resize peaks alongside the real Meta tensor lifetimes;
LTX uses the same graph. PreparedAnimaImage owns deduplicated final CPU slabs and
its immutable box through the pooled host model and per-stage request copy.
Actual retained latent dimensions determine hires/inpaint/decode preparation.

The shared CPU mask feather now uses explicit separable tensor operations and a
single-output bilinear restore, without native convolution workspace. Gaussian
coefficients, radius, reflection, downsampling and threshold rules are preserved;
floating accumulation can differ from the former CPU library convolution.
Real full-res mask parity is therefore required before readiness. GPU feather
continues its existing planned convolution. Bounding-box extraction scans the
contiguous CPU mask directly, avoiding value-sized nonzero/index buffers.

No consolidated build or actual Anima image/mask job has validated this follow-up.
At that checkpoint, GIF/PSD/HDR planning was still pending; the source extension
below now covers those formats. Uploads/metadata ownership and oversized final
working sets remain explicit blockers. This implementation does not close the complete
host admission requirement.


### BMP, TGA and PNM funded plans (source only)

`image_codec_plan.inc` now uses bundled decoder header parsers to quote BMP,
TGA and binary P5/P6 PNM. BMP decodes directly into RGB/RGBA with its palette on
the stack. TGA quotes the decoded image plus heap palette, then old/new output
conversion overlap after palette release. PNM quotes 8/16-bit source output,
channel conversion overlap, and final 16-to-8 overlap. Size arithmetic is checked;
BMP's minimum signed height is rejected before absolute-value overflow. Raw TGA
truncation is rejected before the bundled unchecked row read could expose
unwritten output. PNG/JPEG planners and all funded cleanup hooks are retained.

The LTX codec fixture now includes BMP RGB/palette/RGBA, TGA raw/RLE/palette,
PPM, PGM and 16-bit PGM. These fixtures submit real image-conditioned video work;
that source checkpoint preceded their consolidated build and execution. The
following extension supplies GIF, PSD, HDR and PIC planners; no uncharged
fallback is installed.

### GIF, PSD, Radiance HDR and Softimage PIC funded plans (next source batch)

All remaining bundled decoder families now have explicit physical plans. GIF
first-frame loading quotes three concurrent allocations: RGBA output, RGBA
background and one-byte history. Its metadata inspection uses stack state,
avoiding the allocating public info helper. PSD follows the original eight-bit
load API: even sixteen-bit source data decodes into one RGBA output allocation.
PIC quotes its RGBA intermediate and, when needed, the overlapping RGB result.
HDR quotes the floating-point output plus the larger of its actual RLE scanline
or final byte conversion output; a first-scanline header determines whether
native scanline allocation occurs. Flat HDR truncation is rejected before the
native unchecked read can expose uninitialized RGBE stack bytes.

The existing bundled decoders and HDR conversion execute under the same funded
allocation hooks. There is no replacement codec, uncharged fallback or change
to the normal byte-output API. Arithmetic and input-edge checks precede payload
allocation. Source implementation alone does not prove codec output parity or
peak adequacy; consolidated compilation and actual image-conditioned jobs are
still required. Upload/metadata ownership and oversized final working sets
remain open host-admission requirements.

Malformed PSD section lengths and truncated raw planes are rejected before the
native signed skip operations. PIC requires its full identifying header, and
the bundled PIC decoder returns immediately on payload failure instead of
passing a null RGBA source into RGB conversion. Nine appended LTX cases cover
GIF and transparent GIF, PSD8/16/RLE, HDR flat/RLE and PIC RGB/RGBA; earlier
eighteen codec rows remain unchanged. These additions have not been executed.
