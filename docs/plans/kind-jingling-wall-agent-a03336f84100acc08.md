# Design review — SDXL → Anima → upscale → SDXL, simulated against the model/cache rewrite

STRICTLY READ-ONLY review. Nothing was changed on any host.

## Ground truth

Card `GPU-caaaa9d0-8d98-7bc4-5b72-036f61b558f1` (RTX 3090 Ti, 22585 MiB), `cuda:8` in the
daemon instance starting at `foxburrowd.log:502738` `[03:15:34.631]` (PID 61313), window
`03:51:31 → 03:58:32` on 2026-07-28.

| when | what |
|---|---|
| 03:51:31–40 | SDXL `novaFurryXL_V160#bake=6a9fbb3c3904fb77` (q 30688963/64) |
| 03:52:14.557 | `ESRGAN` for q **30688978** — a job whose denoise ran on Francis + 5070-4 (cross-GPU aux) |
| 03:52:21–03:53:58 | ANIMA q 30688981/88/91 `indigoVoidFurryAnima_betav10`, then q 30689006/12 `zaimix_v20Anima` (`LOAD_DIT` 760 ms) |
| 03:54:21 | SDXL returns (`yiffymix_v52XL`) — cold CLIP-L + CLIP-G + UNet |
| 03:55:33.635 | `reserve_for need=83.6 MiB` → evicts `anima:anima_vae 'zaimix_v20Anima'` (504.8 MiB) |
| 03:56:54.949 | `reserve_for need=838.8 MiB` → evicts BOTH anima DiTs (4009.2 + 4016.3 MiB), 2 passes, ~3.25 s inside SDXL q 30689081 |
| 03:57:06.689 | `UpscalerCache: loaded RealESRGAN_x2plus on cuda:8 (fp16, channels_last, 31.9 MiB)` |
| 03:57:06.811 | `reserve_aux needs 18853.9 MiB, physical floor 14212.7 MiB; evicting 4641.2 MiB (pinned-safe)` → drops vae + clip_l + clip_g + unet of `novaPixelsXL_v20` |
| 03:57:11.5 | next SDXL (`yiffymix_v64XL`) cold-reloads clip_l `payload=2e37516380d1` — the SAME payload it held 84 s earlier — + clip_g + UNet (1615 ms) |

Instance-wide (45.7 min, 9 cards): 7 `reserve_aux` events, **every one evicted**, 22.5 GiB
total evicted purely to size ESRGAN tiles; 21 `UpscalerCache: loaded` vs 19
`- upscaler:rrdbnet` evictions of a 32 MiB model; 884 `+ vae:standalone` / 876 `-`;
76 `DECLINED eviction`.

## Verified code facts that bear on the plan

- **No TensorRT anywhere.** `grep -rniE "tensorrt|nvinfer|IExecutionContext"` → only two stale
  comments (`vram_registry.cpp:150`, `:1254`). `engine=libtorch` is a literal in
  `sdxl_helpers.cpp:477`. The plan's correction is right; the scenario's TRT framing is void.
- The 18.8 GiB ask is `budget = (avail0 + evictable) * 0.90` at `upscale_op.cpp:106`, handed
  straight to `reserve_aux` (`:110`), which treats a *tile-sizing* number as an *admission*
  need (`vram_registry.cpp:1841-1847`).
- Three different aux policies exist on purpose (`esrgan_common.hpp:20-33`):
  `upscale_op.cpp:95-119`, `anima_pipeline.cpp:1372-1387`, `sdxl_helpers.cpp:452-476`.
- `Gpu` is a **logical lane**; `vram_registry_for()` keys on `device.index()`
  (`vram_registry.cpp:1957-1962`); `gpus.cpp:75-82` builds N `Gpu` per `cuda_index`.
- `ModelFamily` (`model_family.hpp:12-21`) has no Upscale/Bgremove/Tagger/Vlm member.
- `quantize_to_fp8()` (`no_init_layers.hpp:223-237`) is DESTRUCTIVE and carries calibration
  state that must survive eviction (`set_fp8_act_scale`).
- `warm_baked` + `"<stem>#bake=<hex>"` are wire protocol (`http_server.cpp:2000-2007`,
  consumed at `bot/src/makefoxsrv/cs/FoxBurrowWorker.cs:690, 2606-2611`).
- `Model::unload_from` is a documented no-op today (`models/upscaler_model.cpp:44-53`);
  `ResidencyToken`/`Gpu::register_resident` are declared and never implemented.

Full findings are returned to the orchestrator as structured JSON, not duplicated here.
