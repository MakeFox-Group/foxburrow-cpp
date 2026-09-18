# Video failure fixes — September 18, 2026

## Causes and changes

- H3 jobs 32458429, 32458662 and 32458665 exhausted the Qwen3 streaming ring
  five times each. The 261 MiB declaration counted final layer weights but
  omitted temporary scale-unswizzling allocations. Measure the actual stream
  loader on Meta, including every temporary allocation and alignment. The
  direct norm loader now supports this metadata pass; its CUDA path is unchanged.
- LTX job 32457581 ran out of workspace virtual addresses while a large free
  durable address range remained available. Workspace can borrow whole free
  granules behind a pinned durable frontier. Charge requested tensor bytes to
  the workspace execution owner and physical granules separately; release
  returns the address range to its original free list.
- Job 32457691 (601 frames, 768 square) repeatedly stalled before VAE decode,
  holding a video reservation and delaying other jobs. Full-context temporal
  windows now provide executable smaller plans. Uniform window sizes also
  prevent edge/interior shapes from inflating the retained reuse pool.
- GPU selection discarded the selected plan's compute estimate and used a
  fixed SM-count bonus. It now includes actual device-specific compute,
  transfer, producer-wait and eviction costs in the placement score.

## Validation

The full VMM suite passes on both physical cards, including a pinned-frontier
borrow with an exact workspace execution budget and complete backing release.
Three outdated checks were replaced: the authoritative ledger refuses spending
already-held capacity before backing reclamation; the owner must release its
live storage explicitly before allocation can progress. Unexpected refusals
still fail the concurrent churn check.

The real LTX VAE comparison uses 76 latent frames and 38-/25-frame temporal
cores. Both comparisons produced zero observed pixel difference against full
context. This numerical check is separate from daemon workload acceptance.

Replay fixtures remain private. They use original production input images and
requests through the real WebSocket protocol. The client now rejects input
attachments on `generate`, which ignores them; image-conditioned requests use
`img2img`. The earlier text-only LTX diagnostic run is not evidence of input
image handling.

Slot assertions now match constrained capability groups to capable physical
lanes. A card's readiness union does not mean every lane carries every family
capability. Scalar idle capacity is the physical comparison; scalar free also
deducts accepted work awaiting placement.

Production INI SHA256 remains
`6b02470aa6b6eb8b9a9892a6aa3d8d6f40b9e9a88206884521d5df431a37ebc1`.
Temporary loopback test configurations do not replace that file. Production
H3 settings and model files remain matched to Sucrose.

The final image-conditioned H3 replays measured about 91 seconds for ten seconds
of video and 42 seconds for five seconds. The owner accepted the five-second result on September 18. This batch
does not establish all other historical performance gates.

A forced streamed H3 diagnostic subsequently passed the corrected ring sizing
but failed its execution workspace budget. Resident load scratch had seeded a
different best-fit workspace history. The follow-up traces streamed forward
workspace separately. LTX follow-up removes redundant padding, residual and
output allocations and avoids decoding the same anchored boundary window
repeatedly. These follow-up changes are awaiting workload validation.

NVIDIA documents the separation between virtual-address reservations and
physical backing in its [VMM guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html).
Temporal context and shuffle phase follow the actual checkpoint architecture;
see the [upstream LTX video VAE](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-core/src/ltx_core/model/video_vae/video_vae.py).
