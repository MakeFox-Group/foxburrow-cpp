# Deterministic prod-shaped test set

## Run it

```
python3 tools/testset/run_testset.py                 # canonical set, parallel 3
```

**The first run is always the canonical set, unchanged**: `fb_testset_v1.jsonl`,
in file order, `--parallel 3`. Only once that passes may it be reshaped or
resized:

```
python3 tools/testset/run_testset.py --parallel 6          # more lanes
python3 tools/testset/run_testset.py --repeat 4            # longer soak
python3 tools/testset/run_testset.py --filter anima        # one family
```

## Pass criteria — all four

| check | required |
|---|---|
| NaN generations (`x_final: mean=nan`) | 0 |
| degenerate-latent tripwires | 0 |
| `[nan-retry]` events | **0** |
| jobs completing | all |

### Sample size — 300 to 700 images minimum

The canonical 278 is the FIRST GATE, not a confirmation. Nothing is "solved"
on fewer than 300-700 completed images (owner's rule), so confirm with:

```
python3 tools/testset/run_testset.py --repeat 2     # 556 jobs
python3 tools/testset/run_testset.py --repeat 3     # 834 jobs
```

This is not pedantry. Measured on ONE build with ONE harness, three
consecutive runs gave 0.000, 0.606 and 0.535 retries per generation. A clean
49-generation window was published as a fix and the next run refuted it. Runs
of 36 and 72 proved nothing and two of this branch's brackets rest on them.
Always state the rep count and the total.

A `[nan-retry]` is **not** a pass. It means the fault fired and the retry
merely survived it. The retry is a backstop for production, not a success
condition for this test.

Read the daemon side with:

```
tools/testset/../../logs/foxburrowd.log     # scope to the LAST "Gpus: lane #0"
```

The log is append-mode across restarts and its timestamps carry no date, so
counting without scoping to the last startup banner mixes runs.

## What is in it

278 jobs, prod-shaped, fixed order:

| family | jobs |
|---|---|
| sdxl | 220 |
| anima | 24 |
| ltx (video) | 12 |
| h3 (video) | 6 |
| upscale | 10 |
| bgremove | 6 |

SDXL model/size/steps/sampler/cfg combinations are **weighted by real prod
frequency**, sampled from 799 distinct combinations observed in
`makefoxbot_test.queue`, restricted to checkpoints present on this box. LTX and
H3 shapes are the prod-observed frames/fps sets.

Mixed families run concurrently on purpose — that is the condition the fp8 NaN
needs, and a single-family test cannot see it.

## Why the jobs are DATA and not a generator

The predecessor, `~/dev/tmp/seed_prod_mix.py`, had a frozen `random.seed(...)`
but read `/tmp/prod_sample.tsv` and `/tmp/local_models.txt`. Both were gone from
`/tmp` by the time it mattered, so the fixed seed guaranteed nothing and the set
could not be reproduced at all. The jobs are therefore frozen on disk and
committed.

    fb_testset_v1.jsonl   sha256 d32f0b7b6b5c4815e08a788f... (278 lines)

Do not regenerate it. If a genuinely new shape is needed, add `_v2` beside it
and leave v1 alone, so results stay comparable across time.
