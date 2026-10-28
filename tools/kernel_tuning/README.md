# Offline kernel choice for the SDXL UNet's linears

`assets/kernel_tuning/table.tsv` is the table `[kernel_tuning] table` points at
(kernel_tuning.hpp, table mode). Nothing is timed during a job: these choices
were made offline on idle cards, 2026-10-28.

How it was made:

1. **Sizes.** Maltose's finished image jobs over 90 days (prod `queue`, ids
   31,000,000 onwards, worker 41: 1,955,928 jobs, 98% SDXL), weighted by
   denoise work (steps x megapixels; hires steps at strength 0.33). The base
   sizes up to 90% of base work (41 sizes) and the hires sizes up to 80% of
   hires work (25 sizes).
2. **Shapes.** Each size's transformer linears at CFG batch 2 (maltose runs
   batch 1): at the 640- and 1280-channel levels, M = 2 x tokens, and per
   level q/k/v (no bias), attention out and proj in/out (bias), GEGLU proj
   (8C x C) and FFN out (C x 4C); plus cross-attention k/v at 77/154/231
   tokens and the time/label embedding linears (M = 2). These match the
   shapes the burrow logged. `sdxl_gemm_shapes.txt` (359 shapes),
   `sdxl_gemm_spot_shapes.txt` (the 48 of the six sizes with the most work).
3. **Benchmark.** `gemm_bench.cpp` on one idle card (taken out of the
   burrow): 20 s of sustained load first (every timing at the power-capped
   steady state), then per shape ATen's at::linear and every zero-workspace
   cuBLASLt configuration, each checked against ATen's output before it is
   timed; a configuration is chosen only if it beats ATen by 3% or more.
   Built beside the burrow's own libtorch:

       g++ -O2 -std=c++20 gemm_bench.cpp -o gemm_bench -I$T/include \
         -I$T/include/torch/csrc/api/include -I/usr/local/cuda/include \
         -Wl,--no-as-needed -L/usr/foxburrow/lib64 -ltorch -ltorch_cuda \
         -ltorch_cpu -lc10 -lc10_cuda -L/usr/local/cuda/lib64 -lcublasLt -lcudart \
         -L/usr/lib64/nvshmem/13 -lnvshmem_host \
         -Wl,-rpath,/usr/foxburrow/lib64:/usr/local/cuda/lib64:/usr/lib64/nvshmem/13
       CUDA_VISIBLE_DEVICES=<uuid> ./gemm_bench 0 < sdxl_gemm_shapes.txt > results.tsv

4. **Table.** `make_table.py results_4070_super.tsv results_4070_ti_spot.tsv`.

Cards: RTX 4070 SUPER (maltose "Crispy", gpu-unlock'd, 220 W) over all 359
shapes; RTX 4070 Ti (maltose "Bob", gpu-unlock'd, 285 W) over the 48 spot
shapes. The two cards' winners differ in 27 of the 34 shapes both ran, so no
card model's choices are applied to another. A shape a card model lacks
takes its nearest M for the same layer, or ATen's path.

Choices are keyed by card model and cuBLASLt version (130700): a library
update or a new card model needs a new run.
