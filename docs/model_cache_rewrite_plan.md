# Unified Model + Cache rewrite

## Context

Model residency, host caching, file loading and quantization are spread across
overlapping abstractions that don't compose: `VRAMRegistry` (per-GPU residency +
eviction), `Cache<Checkpoint>`/`SDXLCheckpoint` (host-RAM source pool — the
FileCache replacement), `ComponentModuleCache<T>` (content-addressed GPU modules,
used by LTX/Wan/Z-Image/Flux2 + SDXL CLIP), and SDXL's bespoke `ComponentManager`
(UNet/CLIP/VAE) + `VAECache` (shared VAE). SDXL is the outlier; there is **no
uniform way to warm a model into RAM ahead of a free GPU**, which is what the
overcommit / CPU-prep behaviour needs — and it's what caused the recent LTX-on-16GB
thrash/OOM cascade (overcommitted video jobs loading weights onto a busy card).

Goal: collapse this into **two concepts** — a device-agnostic, content-addressed
`Model` and a system-RAM `Cache` master store — with per-GPU residency owned by
`Gpu::models_`. This makes CPU-prep/overcommit fall out for free (warm masters in
RAM, never touch a busy card), makes "evict harder → stream" a natural tier ladder,
and unifies all engines. Full design + skeletons: `docs/model_cache_redesign.md`.

**Decisions locked:** (1) bounded pinned-master budget `[caches] pinned_gib`;
(2) RAM-only bakes; (3) no P2P/card→card copy (Gen3 bridges — RAM→GPU beats GPU↔GPU,
so cross-card is affinity-signal only); (4) **reimplement** VRAMRegistry's logic
into `Gpu::models_` up front (not wrap); (5) full scope — all engines + delete all
legacy.

## Target architecture

- **`ModelBase` / `Model<Module>`** (new `include/foxburrow/model.hpp`, `src/model.cpp`):
  device-agnostic, content-addressed (`name()`/`hash()`). Holds a host master +
  `std::unordered_map<int, DeviceCopy>` of disposable per-device copies. Quant/
  precompute (fp8/NVFP4/RoPE) are **internal lazy** forms on the `DeviceCopy`, same
  identity. `on(Gpu&)` materializes/returns the device module (pinned H2D via the
  staging ring); `drop_from(Gpu&)` frees only that copy. `Module` = `SDXLUNet`,
  `CLIPLEncoder`, `AutoencoderKL`, `LtxDiT`, `WanVAE`, etc. `ModelBase` is the
  polymorphic device-agnostic interface the `Cache` and `Gpu::models_` store
  heterogeneously; `Model<Module>` is the typed impl.

- **`ModelCache`** (new; the "System.Cache", `ModelCache::system()`): RAM master
  store. Owns each master's host bytes and the **pinned-vs-pageable policy** (bounded
  `pinned_gib`: N hottest masters page-locked, rest pageable), warmth counters,
  timeout, and disk eviction of cold masters. `operator+=` = insert-if-absent;
  `get(name)`. Folds in today's `Cache<Checkpoint>` + the scattered pinned-pool
  policy. **No caller outside it touches `cudaHostAlloc`.**

- **`Gpu` residency** (`include/foxburrow/gpu.hpp`, `src/gpu.cpp` — extend): gains
  `std::vector<std::shared_ptr<ModelBase>> models_` + `add_model`, `evict`, `find`,
  `vram_used/budget`, and **`reserve(need, hold)`** — into which all of
  `VRAMRegistry`'s logic is hand-ported: min-subset two-tier eviction, the OOM
  ladder (`recover_one_oom`/`hard_teardown`), the fragmentation probe/teardown,
  content-residency sharing (a `Model`'s copy shared across checkpoints when the
  hash matches), cross-card `estimate_eviction` (for placement), `pinned_tokens`/
  transient stage pin, and the foreign-aux (`ForeignAuxScope`) quiescence guard.
  `hold` is the transient "immediately-required model" the running stage sets — the
  design's "no permanent live working set".

- **`resolve(name, gpu, ProduceSpec)`**: warmest-first walk — `gpu.find` → resident
  elsewhere (affinity signal only, no copy) → `ModelCache::system().get` → produce
  (disk load on cpu_load lane, or `bake(base, loras)` on cpu_bake lane) → publish →
  `gpu.add_model`.

- **CPU-prep/overcommit**: a Prep stage becomes `ModelCache::system() += resolve_source(job)`
  (and `+= bake(...)`) with zero GPU touch. The scheduler's one-active-job-per-GPU
  gate (already landed in `scheduler_driver.cpp`) keeps overcommitted jobs off a busy
  card; when it frees, `gpu.add_model` is a fast pinned H2D from the warm master.

## Old → new (delete after replacement proven)

| Legacy (files) | Becomes |
|---|---|
| `VRAMRegistry` (`vram_registry.{hpp,cpp}`), `VRAMReservation` | `Gpu::models_` + `Gpu::reserve`/`evict` + transient stage pin |
| `ComponentModuleCache<T>` (`component_module_cache.hpp`) | `Model<T>` + `ModelCache` (it is the seed — same content-hash key, VRAM-registry hook, `src_pin`→master) |
| `ComponentManager` (`component_manager.{hpp,cpp}`), `get_unet/get_clip/get_vae` | dissolved → `Model<SDXLUNet>`, `Model<CLIPLEncoder>`, `Model<CLIPGEncoder>`, `Model<AutoencoderKL>` |
| `VAECache` (`vae_cache.{hpp,cpp}`) | `Model<AutoencoderKL>` (shared: SDXL + Flux2 + Z-Image) |
| `Cache<Checkpoint>` + `SDXLCheckpoint` host pool (`cache.hpp`, `checkpoint.hpp`) | `ModelCache` masters |
| `PinnedStagingRing` (`pinned_staging.hpp`) | KEPT as DMA transport; `ModelCache` owns the *pin policy* |
| `ModelLoaderGate` (`model_loader_gate.hpp`) | KEPT (disk-read concurrency gate, used by producers) |
| `"<stem>#bake=<hex>"` + `warm_baked` set | first-class baked `Model` in `ModelCache` |
| `UNetCache` (`unet.hpp`), `DeepCache` | KEPT — these are the **DeepCache inference feature**, not model caches |

## Migration steps (each: build green, then WS-gen test before deleting legacy)

1. **Land new types, nothing routed through them.** `model.hpp`/`model.cpp`
   (`ModelBase`, `Model<Module>`, `DeviceCopy`), `ModelCache`, and `Gpu::models_` +
   `add_model/evict/find/reserve` with the ported eviction/OOM/defrag/content-share/
   UAF logic (lift from `vram_registry.cpp`). Compiles alongside `VRAMRegistry`;
   zero behaviour change.
2. **SDXL VAE** → `Model<AutoencoderKL>` (leaf, lowest risk). Rewire
   `ComponentManager::get_vae` + the pipeline VAE call sites (`pipeline.cpp`,
   `sdxl_helpers.cpp`) + Flux2/Z-Image VAE (`flux2_pipeline.cpp`,
   `zimage_pipeline.cpp`). Delete `VAECache`. WS: SDXL txt2img + VAE-heavy hires.
3. **SDXL UNet + bake** → `Model<SDXLUNet>`; port the GPU-resident/CPU bake
   (`pipeline.cpp:1143/1836/2172/2341`, `stage_decomposers.cpp` SdxlBakePrepStage,
   `lora_bake`) into a `bake()` producer that yields a new content-addressed Model.
   WS: baked-LoRA (repro #28974898) + multi-LoRA.
4. **SDXL CLIP** (already `ComponentModuleCache`) → `Model`; retire `ComponentManager`.
   WS: SDXL gen with LoRA on CLIP.
5. **LTX / Wan / Z-Image / Flux2 / Anima** components → `Model` (drop their
   `ComponentModuleCache<T>` statics in `*_pipeline.cpp`; Anima also drops its stray
   `Cache<Checkpoint>` use). WS: SDXL/Z-Image/Flux2 gens by me; LTX/Anima/Wan video
   by the user (i2v).
6. **Route all residency through `Gpu::models_`; delete `VRAMRegistry`**, the per-GPU
   registry lookups (`vram_registry_for`), and fold `oom_recovery.hpp`'s
   `with_oom_recovery` onto `Gpu::reserve`. Update the scheduler's `card_fits`/
   `available_bytes`/`estimate_eviction` calls (`scheduler.cpp`) to `Gpu` methods.
7. **Fold `Cache<Checkpoint>` into `ModelCache`** (`dispatcher.cpp` owner, VLM cache
   `Cache<VLMModel>` stays a distinct typed pool or moves too — decide at that step);
   delete `component_module_cache.hpp`, `cache.hpp`'s checkpoint use. Add the uniform
   CPU-prep producers per engine. Add `[caches] pinned_gib` (`config.{hpp,cpp}`,
   `main.cpp`, `foxburrow.ini.example`).

## Critical files

New: `include/foxburrow/model.hpp`, `src/model.cpp`, `ModelCache` (new hdr/cpp).
Heavily edited: `include/foxburrow/gpu.hpp` + `src/gpu.cpp` (residency + eviction
engine), `src/component_manager.cpp` → dissolved, all `src/*_pipeline.cpp` +
`src/pipeline.cpp` + `src/sdxl_helpers.cpp` (call sites), `src/dispatcher.cpp`
(cache owner + `load_checkpoint_for`), `src/gpu_runner.cpp` (reserve/pin at stage
start), `src/scheduler.cpp` (placement fit/estimate), `include/foxburrow/oom_recovery.hpp`.
Deleted at the end: `vram_registry.{hpp,cpp}`, `vae_cache.{hpp,cpp}`,
`component_manager.{hpp,cpp}`, `component_module_cache.hpp`, `Cache<Checkpoint>` usage.
Reused as-is: `pinned_staging.{hpp,cpp}`, `model_loader_gate.hpp`, `safetensors.*`,
`nf4.*`/`fp8_native.*`/`nvfp4_*` (quant, called from `DeviceCopy` lazy forms).

## Risks

- Eviction/OOM/defrag reimplemented from scratch (per decision) — regressions only
  surface under VRAM pressure. Mitigate: mirror `vram_registry.cpp` logic closely
  in step 1, and run a deliberate pressure test (below) before step 6 retires the
  original. The FOX_DEBUG fault injector (`gpu_runner.cpp`, `FOXBURROW_TEST_INJECT`; REMOVED 2026-11-27, see `arm_test_fault` in `gpu_runner.hpp`)
  exercises the OOM/fault ladders.
- Content-residency sharing (identical CLIP across checkpoints = one resident copy)
  is a real credit/perf feature (`§7.6.2`) — must be preserved in `Model` identity
  (content hash keying already does this).
- Video engines (LTX/Anima/Wan) are i2v and user-tested; I can only WS-test the
  image engines (SDXL/Z-Image/Flux2) directly.

## Verification

- **Build green** after every step (`cmake --build build`).
- **Per-step WS gen** via the daemon at `127.0.0.1:15888` `/api/v1/ws` (same client
  pattern used for the caption tests): submit an SDXL `submit_generate`, confirm a
  valid image comes back; for step 2 also a hires (VAE tiling), step 3 a baked-LoRA
  gen, step 5 Z-Image/Flux2 gens.
- **VRAM-pressure test** before deleting `VRAMRegistry` (step 6): drive two large
  models onto one card so `reserve` must min-subset evict + hit the OOM ladder;
  compare resident set + `/vram` before/after against the old behaviour. Optionally
  `FOXBURROW_TEST_INJECT=4` (OOM) / `=1` (illegal-access) to exercise recovery.
- **Video** (LTX/Anima/Wan i2v): handed to the user after the image engines pass.
- Restart the Silver daemon (dev box) after each deployable step
  (`pkill -x foxburrowd; sleep ~22; relaunch`), confirm `caps`/workers register and
  no CONTENTION/OOM regressions in the log.
