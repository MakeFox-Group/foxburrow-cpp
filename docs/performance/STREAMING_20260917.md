# Resident and streamed execution acceptance

The paired real-daemon fixtures cover SDXL UNet, both CLIP encoders, SDXL VAE,
Anima DiT, and the Anima image VAE. Acceptance remains pending; source review
and compilation do not establish output parity or concurrent execution.

`tools/testset/verify_streaming.py` compares completed resident and streamed
run directories. It requires successful daemon assertions, identical submitted
requests, verified artifact hashes, exact decoded pixels, and actual selected
resident/streamed execution plans. VAE pairs also require matching tile geometry
and encode coverage for image input or pixel-upscaled hires requests.

Each shared executor records a `stream-session` begin/end pair containing job,
stage, attempt, card, lane, unique ring owner, and exact component tenant. The
verifier rejects missing private lane identities, reused owners, mismatched
lifetimes, overlapping ownership of one mutable shell, and missing session
proof for a selected streamed stage. Logical session end precedes fenced ring
retirement; it does not assert that queued device work has already completed.

`[testset] min_stream_concurrency` controls the required number of overlapping
private lanes on one card for the component being compared. The verifier reads
this setting from the streamed run's saved `manifest.json` configuration;
its default is one. The two-worker parity INIs set it to two. Two CLIP sessions
on the same lane cannot satisfy this concurrency requirement. Baseline runs
must actually choose resident plans; the original policy alone is not proof.

Text/denoiser parity fixtures explicitly use untiled VAE geometry (tile2048,
batch1) so a representation change cannot silently change the downstream VAE
tilings and confound the pixel comparison. Separate VAE fixtures cover both
untiled and tiled execution with matching explicit geometry. No pairs have
yet been executed against the private-shell batch.
