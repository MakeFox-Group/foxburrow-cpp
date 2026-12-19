# Foxburrow

Foxburrow is the native inference backend for MakeFox. Its daemon,
`foxburrowd`, runs image generation and editing, video generation, LoRA
training, a local LLM with image input, embeddings, and related image
operations across the NVIDIA GPUs in one Linux host. It uses C++, libtorch and
its own CUDA kernels; everything runs in one process without a Python runtime.

makefoxbot (a private repository) contains `makefoxsrv`, the
production client. That service owns the user-facing queue and chooses which
Foxburrow host receives a job. Foxburrow owns execution within that host:
loading models, placing stages, managing memory, and returning results and
telemetry over `/api/v1` HTTP and WebSocket connections.

## Core goals and requirements

The following interpretation brings together the requirements carried through
the design records, implementation history, and makefoxsrv integration. These
are intended constraints on the system, not a claim that every historical
design promise has been implemented or proven.

- **Minimize host-to-device (H2D) transfers.** Moving weights from system RAM
  into VRAM is a major cost, including when those weights are already cached
  in RAM. Preserve useful GPU-resident weights, route work to the cards and
  hosts that hold them, reuse compatible components, and avoid unnecessary
  eviction/reload cycles. Streaming enables workloads that cannot fit
  resident, but repeatedly transferring blocks has a cost. Measure H2D bytes
  and reloads per completed job alongside load time, throughput, and latency.
  High VRAM occupancy alone is not success.
- **Avoid repeated cold work.** The workload spans far more checkpoints and
  LoRAs than fit in VRAM. Keep useful host masters, share concurrent loads of
  the same model, and reuse prepared or baked variants. A host-cache hit
  avoids disk and preparation work; a usable device-residency hit also avoids
  uploading the weights.
- **Use heterogeneous hardware effectively.** Schedule around each card's
  memory, compute capabilities, permitted operations, and transfer costs.
  Multiple stages may run concurrently on a card, and stages may use different
  cards within a host. Slow PCIe links and limited storage bandwidth are part
  of the operating environment. Adding GPUs must not require duplicating the
  entire host model cache for every worker.
- **Fit the real workload without changing what was requested.** Residency,
  eviction, supported block streaming, and tiling must serve the requested
  model and geometry correctly. Historical acceptance requirements include
  SDXL hires on 12 GiB cards, LTX text encoding on 16 GiB cards, and H3 video
  on a 32 GiB card. These are workload-specific requirements, not guarantees
  that every model, precision, or resolution fits those sizes.
- **Preserve correctness under concurrency.** A stage must retain the weights
  and buffers its kernels use. Refill, LoRA mutation, eviction, cancellation,
  and stream completion must respect ownership and lifetime. Corrupt images,
  NaNs, or a successful retry after corruption are correctness failures, even
  if the API ultimately returns a result.
- **Keep work moving across the fleet.** Advertised openings must reflect
  what the host can execute. Local scheduling and warm-up must not strand
  work while another host could serve it. Capacity refusals, readiness,
  demand, and service-tier urgency are part of the client contract; locality
  optimizations must have bounded waiting and must not starve other families.
- **Account for memory and recover deliberately.** Host masters, device
  copies, active work, pending frees, and driver allocations have different
  lifetimes and costs. Budgets must represent real memory. Recoverable
  pressure should lead to reclamation or reassignment; a damaged CUDA context
  must leave service rather than continue producing results.
- **Keep common mechanisms common.** Model families should use shared
  interfaces for identity, loading, residency, stage execution, errors, and
  profiling. Platform operations belong behind adapters. Adding an engine
  should extend these mechanisms rather than create another private memory
  manager or scheduler. Runtime policy belongs in the INI configuration.
- **Make behavior explainable.** Report actual models, placements, stage
  timings, transfers, memory use, and refusal reasons. Performance and
  correctness claims need evidence from the relevant workload, including
  concurrent execution and the WebSocket path used by makefoxsrv.

## Implemented workloads

Availability depends on installed weights, companion files, GPU capabilities,
and configuration. A shared request field does not imply that every family
implements it.

| Workload | Current implementation |
| --- | --- |
| SDXL | Text-to-image, image-to-image, inpainting, hires, LoRAs, regional prompting, and optional DeepCache. |
| Anima | Cosmos-based image generation, image-to-image and hires, with family-specific attention, quantization, and caching options. |
| MOSS-Image | Image generation and hires with a Qwen3.5 text encoder, 5B DiT (INT8 weights) and FLUX.2 VAE; LoRAs merged into the weights and kept warm, and an `edit` job kind with reference pictures for edit LoRAs. |
| Z-Image-Turbo | Image generation using Qwen3, S3-DiT, and a Flux VAE; block-streamed DiT support. |
| FLUX.2 Klein | Image generation with the Klein pipeline, Qwen3 text encoder, and FLUX.2 VAE. |
| LTX-2.3 | Text-to-video and image-to-video, with video and audio processing; H.264 output through NVENC. |
| MiniMax-H3 | Text-to-video and image-conditioned video with audio; per-request text-encoder and FBCache overrides; LoRAs. |
| LoRA training | SDXL and Anima LoRA training (`train` job kind), with optional per-picture masks taken from the pictures' alpha channel. |
| LLM | A native Gemma 4 engine (`[llm]`): OpenAI-style chat completions with streaming, tool calls, `response_format` JSON constraints, and image input through the Gemma 4 vision encoder. |
| Embeddings | Image encodings for the LLM, Qwen3 text embeddings, and SDXL prompt embeddings (textual inversion files). |
| Upscaling | Native RealESRGAN/RRDBNet with tiled execution. |
| Background removal | RMBG/BiRefNet implementations. |
| Tagging | JTP/Hydra tagging. |

Z-Image and FLUX.2 currently reject input-image requests. SD 1.5 names remain
in registry and capability code, but there is no runnable SD 1.5 pipeline in
the dispatcher. Wan and the VLM captioner (JoyCaption, Qwen2.5-VL) have been
removed. TensorRT is not part of the current build or upscaling path.

Use the live inventory and `samplers_available` advertisement to discover
model names and sampler/scheduler combinations. Do not infer support from a
historical family list or a model filename alone.

## Execution and memory model

Jobs enter a `WorkQueue`. Stage decomposers turn generation jobs into a
dependency graph covering preparation, text encoding, sampling, VAE work,
upscaling, and output encoding as appropriate. `SchedulerDriver` advances
ready work; `Scheduler` chooses placements; `GpuRunner` executes it on lanes
associated with physical cards. Cross-GPU placement is within one daemon;
makefoxsrv routes whole jobs between hosts.

`ModelCache` contains named host-RAM pools of materialized masters. Each model
type belongs to one pool. File identities cover all file bytes; component
identities cover tensor names, dtypes, shapes, and complete payloads. Verified
digests are reused for unchanged file versions, so warm queries do not hash
gigabytes again. LoRA bake identities preserve resolved weight contents,
application order, and exact scales. Display names are not weight identity.

Concurrent requests for the same missing master share its production, while a
separate loader gate limits concurrent cold file loads. Only the SDXL producer
reserves the cold-load estimate; warm hits and waiting callers do not trigger
duplicate reservations or evictions. Device copies can be discarded while
their host master remains available. Device-copy policy selects shared or
private copies, and shared mutable modules use per-copy guards. A warm lookup
adopts the actual retained device copy to avoid another upload.

`ModelSource` is an immutable execution snapshot of a file version. Metadata,
content identity, and cold reads must describe that version. Retained headers
can still size resident weights after a move or replacement, but cold reads
continue opening the captured path and fail if its version changed. A new
source resolves a replacement; the shared header cache invalidates changed
files without retaining their tensor bytes.

`FbCudaAllocator` routes libtorch allocations on managed cards through
`Arena` and `VmmSpace`, with CUDA driver calls behind `VmmDriver`. The current
allocator reserves virtual address space and commits physical memory on
demand. Durable allocations and workspace use separate granule territories
whose boundary moves with demand. Slots and rings support weight reuse and
streaming; their ownership and stream-completion fences govern when storage
may be reused. A watchdog reconciles driver pressure and can return backing
memory to the driver. The [execution manual](docs/html/execution.html) and
[open ledger](TOFIX.txt) describe allocation and graph-capture lifetime work.

The scheduler also uses image/draining/video card modes to coordinate heavy
video work with image traffic. Older plans for unrestricted image/video
co-residency do not describe this mechanism. Profiling informs scheduling,
but formulas, fallback estimates, and recovery paths still exist: the code
does not establish the older promise that every admitted stage is immune to
OOM. Host pool budgets likewise are not a hard cap on process RSS; live
holds, temporary load buffers, and accepted-job overflow can increase memory
use.

## Build

The build targets Linux with NVIDIA CUDA. The repository's recorded working
stack uses libtorch 2.13 with CUDA 13.2. CMake requires libtorch 2.13 or newer;
use a matching toolkit and driver rather than the obsolete cu126 setup from
earlier documentation.

Build dependencies are defined in [CMakeLists.txt](CMakeLists.txt):

- CMake 3.27 or newer, Ninja, and a C++20 compiler compatible with nvcc.
- CUDA toolkit, CUDA driver libraries and NVML; video also needs NVENC at runtime.
- CUDA-enabled libtorch, CUPTI, and NVSHMEM. The current NVSHMEM search paths
  are specific to CUDA 13 installations.
- Boost.System, nlohmann-json, libpng, OpenSSL, jemalloc, and fdk-aac with headers.

CMake fetches pinned spdlog and CUTLASS sources. Default CUDA targets include
Ampere `sm_86`, Ada `sm_89`, and Blackwell `sm_120`, plus PTX. The separate
SageAttention3 target builds for `120a`, so the toolkit must support it even
when the build host has an older GPU.

From the repository root:

```sh
cmake -S . -B build -G Ninja \
  -DTorch_DIR="$HOME/libtorch-2.13/share/cmake/Torch"
cmake --build build --target foxburrowd --parallel 4
```

Adjust the libtorch path and build parallelism for the machine. Release is
the default, with optimization, line information, frame pointers, and LTO
when supported. The executable uses shared libraries; it is not a standalone
static binary. No model weights are downloaded by the build.

Warnings are errors under the shared build policy, including vendored
headers and the SageAttention3 target. Warning sources must be corrected
without suppressions or target exemptions.

## Configure and run

Use an explicit `--config` path. The checked-in
[INI example](conf/foxburrow.ini.example) supplies an active 32 GiB default
host pool and current tokenizer settings. Size the pool for available RAM,
set model paths and enabled GPU UUIDs, and enable the server before use.
[src/config.cpp](src/config.cpp) defines accepted keys and validation;
[config.hpp](include/foxburrow/config.hpp) contains the default values.
Boolean spellings, full integer values, finite floating-point values, and
numeric ranges are validated with named configuration errors.

For a basic SDXL setup, create `conf/foxburrow.ini` along these lines. Replace
the checkpoint path and GPU UUID, and choose a host-cache budget appropriate
for available RAM and the models you intend to keep. `32` GiB below is an
example, not a hardware minimum. Relative asset paths assume the repository
root is the working directory.

```ini
[server]
enabled = true
address = 127.0.0.1
port = 15888

[dirs]
checkpoints = /path/to/sdxl-checkpoints

[tokenizers]
clip = assets/tokenizer
qwen3 = assets/qwen3_tokenizer
t5 = assets/t5_tokenizer

[cache-1]
size_gib = 32
default = true

[GPU-REPLACE-WITH-UUID-FROM-NVIDIA-SMI]
enabled = true
allow_ops = generate
deny_capabilities = sd15, sd15_hires, zimage, zimage_hires, flux2, flux2_hires, anima, anima_hires, ltx, h3
parallel_stages = 1
```

Obtain UUIDs with `nvidia-smi -L`. Only enabled cards with matching sections
participate. At least one positive-sized `[cache-N]` pool is required; a
default pool claims all types not assigned elsewhere. The old
`checkpoint_gib`, `lora_gib`, `vae_gib`, and `ltx_gib` cache budgets and the
per-GPU `capabilities` key are rejected.

Add `[dirs] loras`, `vaes`, `upscalers`, or other family directories as
needed, and adjust the operation and capability gates to match. SDXL can use
its embedded VAE; a standalone override requires the corresponding file and
`[vae] sdxl` setting. CLIP assets are required at startup; Qwen3 and T5 assets
serve the families that use them. LTX and H3 also need their own companion
weights and tokenizer data. The repository supplies tokenizer assets, not a
complete model installation.

The checkpoint/LoRA registry discovers and hashes files in the background,
walking checkpoints before LoRAs. It publishes ready inventory incrementally
and watches for filesystem changes. It maintains full-file and data-section
SHA-256 identities and per-directory `.fpcache` files. Workers publish a ready
identity only while they own the current file-version attempt. A move or
replacement that changes the recorded version requires full verification;
legacy fingerprint formats also require verification before reuse. Discovery
and loading use the same bounded safetensors metadata parser. A listening
API does not mean the entire catalog is ready; missing directories are
logged and skipped. Check inventory and startup logs before sending work.

```sh
./build/foxburrowd --config conf/foxburrow.ini
```

For network access, set `[server] address` and `api_token` explicitly. An empty
token disables authentication. HTTP and the WebSocket upgrade accept
`Authorization: Bearer <token>` or `?apikey=<token>`.

### Installation with systemd

```sh
sudo cmake --install build
```

The default prefix is `/usr/foxburrow`. Installation copies the daemon,
libtorch shared libraries, assets, and `conf/settings.ini.example`, and
creates `data/profiles` and `logs`. A root install creates the configured
service account, sets ownership, writes `foxburrow.service`, and reloads
systemd. The default account is `makefoxbot`; override it with `-DFB_USER=...`
at configure time. Set a different prefix with `-DCMAKE_INSTALL_PREFIX=...`
at configure time too, because the service embeds that path.

Create `/usr/foxburrow/conf/settings.ini` with the chosen settings and asset
paths under `/usr/foxburrow/assets`. Ensure the service account can read the
model directories and write its runtime data and fingerprint caches. An
install preserves the live settings file and does not start or restart the
daemon. Once configuration is ready:

```sh
sudo systemctl enable --now foxburrow
```

The daemon writes its own log under the installation prefix's `logs/`
(segments, with `logs/foxburrowd.log` the symlink to the live one; see
`docs/OPERATIONS.md`), and the unit uses the prefix as its working directory. Driver and system-library
dependencies still need to be installed on the target host.

## Client interface

All routes use `/api/v1`; the default port is `15888`.

| Surface | Purpose |
| --- | --- |
| `GET /api/v1/ws` (WebSocket upgrade) | Production job submission, inventory, status, progress, results, and fleet coordination. |
| `GET /api/v1/status`, `/capacity`, `/gpus` | Host status, capacity, and GPU information. |
| `GET /api/v1/models/all`, `/loras` | Registry inventory. Auxiliary inventories include `/upscalers`, `/taggers`, and `/bgremovers`. |
| `GET /api/v1/vram`, `/vram/map`, `/host_cache` | Memory accounting, allocator layout, and host-master cache state. |
| `/api/v1/jobs` and `/api/v1/jobs/<id>` | Job inspection; `DELETE /api/v1/jobs/<id>` requests cancellation. |
| `/api/v1/jobs/<kind>` | Tooling submission paths for generation and image operations. |
| `GET /api/v1/llm/models`, `POST /api/v1/llm/tokenize`, `POST /api/v1/llm/chat/completions` | The local LLM, OpenAI-style. |

The production exchange starts with `welcome`, inventory pages, and status
updates. makefoxsrv reads models, limits, warm residency, and `slots_v2`
groups. A group describes openings that each accept one of its capabilities;
its capabilities are alternatives, not independently additive capacity.
Legacy `slots` information is still emitted alongside it.

makefoxsrv sends a `claim` containing a job ID, request ID, attempt epoch,
kind, and parameters. Input bytes follow the JSON command as a binary
message when `payload_bytes` is nonzero. The daemon answers with a claim
result or refusal, then emits job events and `result_ready`. Binary outputs
follow their result metadata; JSON results are inline. Clients acknowledge
received results with `result_ack`, echoing the `result_token` from that
result. Terminal records repeat in `terminal_jobs` until `ack_terminals`
echoes each `{id, terminal_token}` in its `entries` array. The daemon advertises
`delivery_ack_version=2` and requires exact tokens; deploy the corresponding
makefoxbot client update with it. Attempt ownership and delivery revisions
protect reused IDs from late callbacks and acknowledgements. This state is
in memory and is lost when the daemon restarts.

Each WebSocket session bounds queued and active output together to 512 MiB
and 1,024 messages. Binary results over 64 MiB use a retained-result REST
handoff when the client opts into `result_rest_v1` in `hello`. The updated
makefoxsrv fetches the exact revision and checks its accepted claim epoch
before delivery; it then releases that revision with `If-Match`. Deploy both
repository updates to use this path. Older clients retain the bounded
WebSocket path.

WebSocket output and retained-result downloads progress in 64 KiB chunks
with a 30-second progress deadline. A stalled or exhausted connection closes
without acknowledging retained bytes. See the [protocol manual](docs/html/protocol.html)
for negotiation, input limits, recovery, and result retention.

`demand`, `cache_map`, and readiness `hint` messages let makefoxsrv coordinate
pending work and host warming. The current cold-checkpoint claim gate is
SDXL-specific and feature-advertised; it is not a universal prerequisite
for every family. The bot distinguishes capacity/routing refusals, invalid
requests, and GPU faults when deciding whether to reassign, fail a job, or
take a host out of routing.

Tools can use `submit_generate`, `submit_img2img`, and other supported
`submit_<kind>` messages without implementing fleet dispatch. Video uses
`generate` or `img2img` with an LTX/H3 model and video parameters such as
`frames` and `fps`; there is no separate `submit_video` command.

For the local unauthenticated example above, inspect status and ready SDXL
models, then substitute a returned model name:

```sh
curl --fail --silent --show-error http://127.0.0.1:15888/api/v1/status
curl --fail --silent --show-error http://127.0.0.1:15888/api/v1/models/sdxl

curl --fail --show-error --get \
  http://127.0.0.1:15888/api/v1/jobs/generate \
  --data-urlencode 'model=REPLACE_WITH_READY_MODEL_NAME' \
  --data-urlencode 'prompt=a fox in a woodland clearing' \
  --data-urlencode 'width=640' \
  --data-urlencode 'height=768' \
  --data-urlencode 'steps=20' \
  --data-urlencode 'seed=1' \
  --data-urlencode 'wait_timeout=120000' \
  --output out.png
```

The current REST submission handler waits for completion and returns the
result body. `wait_timeout` is in milliseconds, defaults to 60,000, and is
clamped to 1–120,000. `wait=true` does not select an asynchronous/synchronous
mode. Accepted responses carry `X-Job-Id` and a `Location` for polling;
timeout/failure bodies also include `job_id` and `location`. A timeout leaves
the job running: poll that handle or request cancellation before deciding
whether to resubmit. Successful result responses include an `ETag`; echo it
in `If-Match` when deleting `/api/v1/jobs/<id>/result`. For asynchronous
submission and long-running work, use WebSocket.
REST image-input operations take image bytes in the body and parameters in
the query string, rather than the WebSocket JSON envelope.

## Reading and validating the implementation

Start with these sources when extending the documentation:

| Concern | Entry points |
| --- | --- |
| Startup and configuration | [main.cpp](src/main.cpp), [config.cpp](src/config.cpp), [service template](conf/foxburrow.service.in) |
| HTTP/WS behavior | [http_server.cpp](src/http_server.cpp), [error classes](include/foxburrow/events.hpp) |
| Discovery and model identity | [model_registry.cpp](src/model_registry.cpp), [content_digest.hpp](include/foxburrow/content_digest.hpp), [content_key.hpp](include/foxburrow/content_key.hpp), [model_source.hpp](include/foxburrow/model_source.hpp) |
| Host masters and device copies | [model_cache.cpp](src/model_cache.cpp), [model_base.hpp](include/foxburrow/model_base.hpp), [host_warmer.cpp](src/host_warmer.cpp) |
| Jobs and placement | [work_queue.cpp](src/work_queue.cpp), [stage_decomposers.cpp](src/stage_decomposers.cpp), [scheduler_driver.cpp](src/scheduler_driver.cpp), [scheduler.cpp](src/scheduler.cpp) |
| Execution and memory | [gpu_runner.cpp](src/gpu_runner.cpp), [cuda_allocator.cpp](src/cuda_allocator.cpp), [cuda_arena.cpp](src/cuda_arena.cpp), [vmm_space.cpp](src/vmm_space.cpp) |

In makefoxbot, the corresponding integration lives in
`src/makefoxsrv/cs/FoxBurrowWorker.cs`, `FoxBurrowLedger.cs`,
`FoxQueue.Dispatch.cs`, and `ErrorClass.cs`. Read the client and server
together: old credit-frame declarations and comments do not by themselves
describe the active dispatch protocol.

[WORKING_PLAN.txt](WORKING_PLAN.txt), [docs/plans](docs/plans),
[docs/redesign](docs/redesign), and the older cache/allocator documents
preserve design intent and incident history. Their completion labels,
hardware measurements, and operating instructions are dated records. They
contain superseded mechanisms and should not be treated as current setup
instructions or proof that a feature works.

[docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) holds the standing requirements
the code is held to. [docs/LLM_DESIGN.md](docs/LLM_DESIGN.md) describes the
LLM engine. [TOFIX.txt](TOFIX.txt) contains open work only; corrected findings
are removed with their repair commits, and earlier evidence remains in Git
history. The [HTML manual](docs/html/index.html) describes mechanisms and
known limits, and the [remediation re-audit](docs/html/remediation-audit.html)
is a dated record of one audit round.

Changes are validated by building and running production-shaped workloads
(the WebSocket testset below) on a dedicated test host before they are rolled
out to the production hosts.

The repository includes focused diagnostic tools such as `vmm_check`,
`layout_check`, and `fp8_layout_check`, plus WebSocket workload tooling under
[tools/testset](tools/testset). Build and run checks appropriate to the
subsystem changed. `vmm_check` exercises the VMM layer; a pass does not
validate the allocator shim, all stream lifetimes, or complete pipelines.
The old soak and audit scripts also need checking against the current API
and local environment before use. GPU workload validation belongs on an
explicitly selected test host with known model files and capacity.

## License

MIT. See [LICENSE](LICENSE). Model weights and third-party dependencies have
their own licenses.
