# foxburrow-cpp

Multi-GPU image-generation inference daemon. Native C++ on libtorch, no
Python at runtime. Built for fleets that need to keep dozens of
checkpoints and hundreds of thousands of LoRAs hot across heterogeneous
hardware without paying a per-request load tax.

A single binary (`foxburrowd`) ships:

- **SDXL** pipeline — t2i, img2img, hires-fix (RealESRGAN + VAE encode),
  regional prompting (`ADDCOMM` / `ADDCOL` / `ADDROW` / `ADDBASE` in
  both attention and latent modes), 10 samplers × 2 sigma schedules,
  optional DeepCache acceleration.
- **Z-Image-Turbo** pipeline — bf16 and fp8-mixed Qwen3-4B text
  encoder, S3-DiT, Flux VAE, with per-tensor dtype dispatch on mixed
  precision files.
- **Background removal** — RMBG-2.0 / BiRefNet-Swin / BiRefNet-Deform.
- **Image tagging** — JTP-Hydra and WD14-class taggers, pinned per-GPU
  with a dedicated CUDA stream so tagging never contends with the main
  generation lane.
- **VLM captioning** — JoyCaption with an NF4-quantized fused-GEMV
  kernel, sm_89 + sm_120 multi-arch.
- **RealESRGAN upscaling** — TensorRT-compiled engines cached per
  (arch × resolution).

## Why it exists

Inference servers in this space typically embed a Python runtime and
pay the cost of process spawn, GIL contention, and large per-GPU
worker memory just to keep more than one model warm. foxburrow-cpp is a
multi-threaded native daemon that loads `.safetensors` weights directly
via libtorch and runs every pipeline stage in-process. The result:

- **One process, many GPUs.** Cross-GPU stage composition is
  first-class — the placement planner can put the SDXL UNet on one
  card, the VAE on another, CLIP on a third, and the dispatcher will
  copy activations across the PCIe bus as needed. The fleet is
  designed around a permanent PCIe Gen3 ceiling (5.7 GB/s); placement
  decisions are scored against that bandwidth limit, not pretend it
  doesn't exist.
- **Per-GPU residency cache.** A real measured VRAM registry with
  LRU + frequency + reload-cost eviction. Components hot-swap between
  GPUs without unloading and reloading the whole pipeline.
- **A1111/Forge-compatible model registry.** Both the full-file
  SHA-256 (matches A1111's `cache.json` and the 10-char short hash)
  and the kohya/AddNet data-section SHA-256 (matches civitai's AutoV2
  and kohya's `sshs_model_hash`) are computed in a single sequential
  read pass. Hashing happens in the background on a configurable
  thread pool; live requests against an un-hashed dependency bump it
  to the front of the queue and only the requesting connection waits.
- **Per-subdirectory `.fpcache`.** Designed for 200k+ LoRAs
  categorized by subdir — moving a subtree never invalidates
  fingerprints in another subtree.
- **Async-only API with a `?wait=true` shortcut.** A single REST +
  WebSocket surface under `/api/v1`. The wait shortcut collapses the
  poll loop without re-introducing a synchronous internal path.

## Quick start

### Prerequisites

- Linux x86_64 with CUDA 12.6+ and a recent NVIDIA driver.
- libtorch (cu126 build) extracted to `~/libtorch` — override at
  configure time with `-DTorch_DIR=...`.
- TensorRT 10.x (`libnvinfer`, `libnvinfer_plugin`).
- System packages: `cmake` ≥ 3.27, `ninja`, a C++20-capable
  compiler (gcc 13+ or clang 17+), `boost` (system component),
  `nlohmann-json`, `spdlog`, `libpng`, `openssl-devel`,
  `cuda-toolkit`.
- Multi-arch CUDA build targets sm_89 (Ada / 4060 Ti / 4070) and
  sm_120 (Blackwell consumer / 5070+); PTX is included for forward
  compatibility.

### Build

```sh
cmake -B build -G Ninja
ninja -C build foxburrowd
```

The build is `-O3 -DNDEBUG` with LTO enabled by default. Override
`CMAKE_CUDA_ARCHITECTURES` at configure time if you only need one
arch.

### Configure

```sh
cp conf/foxburrow.ini.example conf/foxburrow.ini
$EDITOR conf/foxburrow.ini
```

At a minimum, set `[server] enabled = true`, point each `[dirs]` key
at a real directory, and add a `[GPU-<canonical-uuid>]` section for
each card you want to use (UUIDs from `nvidia-smi -L`). The example
file documents every key the parser accepts.

For authenticated deployments, set `[server] api_token = ...` to any
long random string. Clients pass it as `Authorization: Bearer <token>`
or `?apikey=<token>`. Leaving it commented out enables dev mode (the
daemon logs an `UNAUTHENTICATED` warning at startup).

### Run

```sh
./build/foxburrowd --config conf/foxburrow.ini
```

Health check:

```sh
curl http://127.0.0.1:15888/api/v1/capacity
```

Generate an image:

```sh
curl -o out.png \
  "http://127.0.0.1:15888/api/v1/jobs/generate?wait=true&wait_timeout=120000&prompt=a%20fox&steps=20&model=<checkpoint-stem>"
```

Stream job events:

```python
import asyncio, json, websockets
async def watch():
    async with websockets.connect("ws://127.0.0.1:15888/api/v1/ws") as ws:
        async for msg in ws:
            print(json.loads(msg))
asyncio.run(watch())
```

## Documentation

- [docs/api_blueprint.md](docs/api_blueprint.md) — canonical /api/v1
  reference: routes, query/body shape, error envelopes, WebSocket
  protocol, sampler/scheduler matrix, LoRA resolution rules.
- [docs/scheduler.md](docs/scheduler.md) — internal scheduler,
  JobStore, TrafficStats, RequestRouter, LayoutPlanner architecture.
- [conf/foxburrow.ini.example](conf/foxburrow.ini.example) —
  documented configuration template.
- [models/README.md](models/README.md) — what goes in each
  `[dirs]` subdirectory and how the daemon classifies it.

## License

MIT — see [LICENSE](LICENSE).
