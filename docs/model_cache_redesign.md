# Unified Model + Cache redesign

Status: DESIGN / skeletons. No behaviour change yet — this doc is the target we
migrate toward incrementally (each step WS-tested with real gens).

## 1. Why

Model residency, host caching, file loading and quantization are currently spread
across a pile of overlapping, half-unified abstractions:

| Concern | Today | Problem |
|---|---|---|
| Per-GPU VRAM residency + eviction | `VRAMRegistry` (one per device) | bespoke token/entry API, separate from the modules it tracks |
| Host-RAM source pool (byte-budgeted LRU) | `Cache<T>` (`Cache<Checkpoint>` → `SDXLCheckpoint`) — *replaced the old FileCache* | holds opaque "source bytes" + a loader closure + `src_pin`, not a real model |
| GPU module cache (content-addressed) | `ComponentModuleCache<T>` (LTX/Wan/Z-Image/Flux2, SDXL CLIP) | good, but only 4½ engines use it |
| GPU modules for SDXL | `ComponentManager` (per-checkpoint) + `UNetCache` (UNet) + `VAECache` (VAE, shared w/ Flux2/Z-Image) | SDXL-bespoke; UNet/VAE never moved onto the template |
| Pinned host memory | `PinnedStagingRing` (small fixed DMA ring, *no* per-model pinning) | policy (what's worth pinning) lives nowhere |
| LoRA bakes | ad-hoc "`<stem>#bake=<hex>`" resident UNet + `warm_baked` set | a bake is really "a model that doesn't exist yet" but isn't modelled as one |

`FileCache` is already gone (comments/log-strings only). `DeepCache` is an
inference optimization (denoise-step feature reuse), NOT a cache — out of scope.

The result: SDXL is an outlier, there's no uniform way to warm a model into RAM
ahead of a free GPU (the overcommit/CPU-prep goal), and "evict harder → stream"
has nowhere clean to live.

## 2. Target shape

Two concepts, symmetric:

- **`Model`** — one *device-agnostic* logical weight set (a UNet, a VAE, a DiT…).
  Identity is its **content** (`name`/`hash`). Representation (dtype, fp8/NVFP4,
  precomputed buffers) is **internal and lazy**. A LoRA bake produces a **new**
  Model (new hash/name); quantization does **not** change identity.
- **`Cache` (system RAM)** — the **master store**. Owns every Model's host weights,
  decides per-model **pinned vs pageable** by warmth, evicts cold masters to disk.

Residency is just *where copies of a Model exist*:

- **`Gpu`** owns `models_` — the list of Models with a **device copy** on that card.
  A device copy is **cheap and disposable**: evicting it frees only the device
  tensors; the RAM master survives, so re-loading (here or on another card) is a
  fast pinned H2D, never a disk read. The **RAM `Cache` is the persistent master**;
  a Model may be simultaneously mastered in RAM and copied on cuda:0 and cuda:1.

The tiered cost ladder (the "evict harder → stream" the pipeline wanted):

```
GPU copy   →  (evict: free device tensors)      cheap
RAM master →  (evict: drop to disk)             the real cost
disk       →  (load / bake)                     cold
```

Everything is an abstraction/overload over these:

```cpp
gpus[1].add_model(unet);      // materialize a device copy on cuda:1 (pinned H2D)
System.Cache += anima_vae;    // publish a master into RAM
```

## 3. Class skeletons

### 3.1 `Model<Module>` — device-agnostic component

```cpp
// Module = SDXLUNet | CLIPLEncoder | AutoencoderKL | LtxDiT | WanVAE | ...
template <class Module>
class Model {
public:
    // ---- identity (content-addressed) ----
    const std::string&    name() const;   // "indigoFurryMix" | "indigoFurryMix#bake=ab12ef"
    ComponentPayloadHash  hash() const;    // digest(base weights + lora stack + arch + dtype-family)
    const char*           kind() const;    // "sdxl_unet","sdxl_vae","ltx_dit",... (telemetry/registry subkind)

    // ---- host master (owned by Cache; see §3.3) ----
    std::size_t           host_bytes() const;         // RAM footprint of the master at its dtype
    bool                  master_pinned() const;       // Cache decides; queryable for transfer planning

    // ---- device copies ----
    // Materialize (or return) THIS model's module on `gpu`, DMA'd from the master via
    // the PinnedStagingRing. Registers the copy in gpu.models_. Idempotent.
    Module&               on(Gpu& gpu);
    bool                  resident_on(const Gpu& gpu) const;
    std::size_t           device_bytes(const Gpu& gpu) const;   // copy footprint incl. materialized quant forms
    void                  drop_from(Gpu& gpu);                    // free ONLY this card's copy; master untouched

    // ---- lazy internal representations (NOT separate Models) ----
    // Quantized / precomputed forms hang off the per-device copy, built on first use.
    // e.g. the fp8 GEMM weights, NVFP4 packed blob, RoPE tables. Same name/hash.
    Fp8Weights&           fp8(Gpu& gpu);
    Nvfp4Weights&         nvfp4(Gpu& gpu);

private:
    std::string           name_;
    ComponentPayloadHash  hash_;
    HostWeights           master_;                 // device-agnostic CPU weights (pinned|paged by Cache)
    std::unordered_map<int /*device*/, DeviceCopy> copies_;   // materialized module + lazy quant forms
    std::atomic<uint64_t> access_count_{0};        // warmth (drives Cache pin/evict + GPU LRU)
};
```

`DeviceCopy` holds the live `Module` plus any lazily-built quant forms for that
device; it's what a `Gpu` frees on eviction.

### 3.2 `Gpu` — per-device residency (subsumes VRAMRegistry's per-GPU half)

```cpp
class Gpu {                                   // existing object, extended
    // ... existing Power/Busy/active_model/... ...

    // Materialize a device copy of `m` here (pinned H2D from its master). Evicts
    // coldest disposable copies first if room is short. Throws only if `m` cannot
    // fit even an otherwise-empty card (caller then tiles/streams).
    Module&      add_model(const std::shared_ptr<Model>& m);

    // Resident-here lookup by content name — step 1 of resolve() (§3.4).
    std::shared_ptr<Model> find(const std::string& name) const;

    void         evict(Model& m);                 // drop this card's copy (master stays)
    std::size_t  vram_used()   const;             // Σ device_bytes over models_
    std::size_t  vram_budget() const;             // physical − context − off-ledger

    // Make room for `need` bytes, keeping only `hold` (the immediately-required
    // model of the running stage). Evicts everything else, coldest-first — there is
    // NO permanent "live working set", per design. Returns achieved free bytes.
    std::size_t  reserve(std::size_t need, const Model* hold);

private:
    std::vector<std::shared_ptr<Model>> models_;  // resident device copies, warmth-ordered
};
```

The RAII reservation (`VRAMReservation`) and the OOM-ladder move onto `Gpu::reserve`
+ a small guard; `hold`/pin is a **transient property the running stage sets**, not a
tier baked into the Model.

### 3.3 `Cache` — system-RAM master store (subsumes `Cache<Checkpoint>` + pinned policy)

```cpp
class Cache {
public:
    static Cache& system();

    // Publish a master (insert-if-absent, keyed by name/hash). Sugar:
    Cache&                 operator+=(std::shared_ptr<ModelBase> m);
    std::shared_ptr<ModelBase> get(const std::string& name);   // hit → warm (maybe promote to pinned)
    bool                   contains(const std::string& name) const;

    // Byte budgets from [caches]: total host budget, and the pinned sub-budget.
    void                   set_budgets(std::size_t host_bytes, std::size_t pinned_bytes);

private:
    // INTERNAL policy — nobody else touches cudaHostAlloc:
    //  • warmth ranking (access_count + recency) decides pinned vs pageable
    //  • hottest masters live in page-locked RAM (full-PCIe H2D); colder go pageable
    //  • host-budget pressure evicts coldest masters to disk; a cold-master timeout
    //    demotes pinned→pageable→dropped
    void promote_pinned(ModelBase&);   void demote(ModelBase&);   void evict_coldest_to_disk();
    std::size_t host_budget_ = 0, pinned_budget_ = 0;
    // pinned pool (page-locked) + pageable map + warmth/timeout bookkeeping
};
```

Note the deliberate shift from today: the `PinnedStagingRing` stays as the **DMA
transport** (chunked pageable→pinned→device), but the Cache may *also* keep whole
hot masters page-locked. Open decision §5.

### 3.4 Resolution — the one warmest-first entry point

```cpp
// Find or PRODUCE `name` ready to run on `gpu`. Ties the tiers together:
//   1. gpu.find(name)                        → already a copy here (free)
//   2. any other Gpu has it                  → affinity signal ONLY: prefer re-placing
//                                              the stage onto that card. We do NOT
//                                              P2P/card→card copy — on the prod Gen3
//                                              bridge topology a pinned RAM→GPU reload
//                                              (step 3) beats a cross-card copy, so a
//                                              stage that can't move just falls through.
//   3. Cache.system().get(name)              → RAM master → gpu.add_model() (H2D)
//   4. produce it:                           → NOT present anywhere:
//        - clean model  → disk load  (cpu_load lane) → Cache += → add_model
//        - baked model  → bake(base, loras)          → Cache += → add_model
std::shared_ptr<ModelBase> resolve(const std::string& name, Gpu& gpu, const ProduceSpec&);
```

### 3.5 Bake — a producer of new Models

```cpp
// Resolve the base (recursively, via resolve()), apply the LoRA stack on the HOST
// (cpu_bake lane, no GPU), yielding a NEW Model with a new hash/name; publish it.
// This is exactly "a model that doesn't exist yet, so make it" — same shape as a
// cold disk load, just a different producer.
std::shared_ptr<Model<SDXLUNet>> bake(const std::string& base_name, const LoraStack&);
```

### 3.6 Overcommit / CPU-prep falls out

A prep stage is simply "populate RAM masters with no GPU touch":

```cpp
// cpu_load lane: Cache.system() += resolve_source(job);          // disk → RAM master
// cpu_bake lane: Cache.system() += bake(base, job.loras);        // + host bake
```

The scheduler's **one-active-job-per-GPU** gate (already landed) keeps overcommitted
jobs off the card until it's free; when it frees, `gpu.add_model(master)` is a fast
pinned H2D from the already-warm master. Uniform across every engine — no per-engine
prep class.

## 4. Old → new mapping

| Legacy | Becomes |
|---|---|
| `VRAMRegistry` (per-GPU entries, touch, LRU, evict hooks) | `Gpu::models_` + `Gpu::evict`/`reserve` |
| `VRAMReservation` / OOM ladder | `Gpu::reserve` + transient stage pin |
| `Cache<Checkpoint>` + `SDXLCheckpoint` host pool | `Cache` of `Model` masters |
| `ComponentModuleCache<T>` | `Model<T>` device copies + `Cache` masters (subsumed) |
| `ComponentManager` | dissolved → `Model<SDXLUNet>`, `Model<CLIPLEncoder>`, `Model<CLIPGEncoder>`, `Model<AutoencoderKL>` |
| `UNetCache`, `VAECache` | dissolved into the corresponding `Model<...>` |
| `PinnedStagingRing` | kept (DMA transport); Cache owns the *policy* of what's pinned |
| `"<stem>#bake=<hex>"` + `warm_baked` | first-class baked `Model` + Cache membership |
| `DeepCache` | untouched (inference feature, not a cache) |

## 5. Decisions (locked)

1. **Bounded pinned-master budget.** A `[caches] pinned_gib` sub-budget: the N
   hottest masters are page-locked (full-PCIe reload), the rest pageable. Not
   ring-only — but the pinned set is bounded, not "pin everything hot."
2. **RAM-only bakes** for now. A bake lives only in the RAM `Cache`; after a restart
   it is re-baked on demand. Disk-persisted baked store is a possible later add
   (its invalidation cost is deferred, not designed yet).
3. **No cross-card (P2P) copy.** The prod boxes' PCIe Gen3 bridge chains make GPU↔GPU
   slower than a pinned RAM→GPU reload, so `resolve()` step 2 is an **affinity signal
   only** — prefer to re-place the stage where a copy already lives; a stage that
   can't move reloads from the RAM master (step 3). Card→card DMA is never used.
   (Consistent with the existing "design around the Gen3 ceiling" fleet rule.)

## 6. Migration order (incremental, each step WS-tested)

1. Land `Model<T>`, `DeviceCopy`, `Gpu::models_`/`add_model`/`evict`/`reserve`,
   `Cache` — **alongside** the existing code, nothing routed through them yet.
2. Route **SDXL VAE** through `Model<AutoencoderKL>` (leaf, lowest risk); delete
   `VAECache` once SDXL+Flux2+Z-Image are moved. → WS: SDXL txt2img + a VAE-heavy hires.
3. Route **SDXL UNet** through `Model<SDXLUNet>`, port the LoRA-bake path as a
   `bake()` producer; delete `UNetCache`. → WS: baked-LoRA + multi-LoRA gen.
4. Route **CLIP** (already on `ComponentModuleCache`) onto `Model`; retire
   `ComponentManager`. → WS: SDXL gen.
5. Route **LTX / Wan / Z-Image / Flux2** components onto `Model`; retire
   `ComponentModuleCache`. → WS: each engine (video via the user).
6. Move residency truth into `Gpu::models_`; delete the per-GPU half of
   `VRAMRegistry`. Fold `Cache<Checkpoint>` into `Cache`.
7. CPU-prep stages for every engine become the two-line §3.6 producers.

Nothing is deleted until its replacement is proven with a real gen through the WS.
