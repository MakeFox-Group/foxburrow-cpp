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

    fb_testset_v1.jsonl   sha256 6882e5f75153f408221d4f9f... (278 lines)

Do not regenerate it. If a genuinely new shape is needed, add `_v2` beside it
and leave v1 alone, so results stay comparable across time.

### Corrections made to v1 (2026-08-22)

**Invalid samplers (6 rows).** SDXL's `parse_sampler` accepts only
`euler`, `euler_a`, `heun`, `dpmpp_2m`, `dpmpp_2m_sde`, `dpmpp_sde`,
`dpmpp_2s_a`, `unipc` and `ddim`. Five rows carried `er_sde` and one carried
`Restart`; both throw `invalid sampler ... for SDXL models`, which is
ParamInvalid — terminal, never re-queued. `Heun` is fine and was left alone.

**Missing input images (16 rows).** Every `upscale` and `bgremove` row failed
on every run with `{"error": "upscale: expected binary attachment"}` because
the harness never passed `--in`. Those are the only rows that exercise the
upscale/bgremove admission path — the family whose per-model working set was
being reported as 25.8 GiB — so the set could neither catch that bug nor
confirm its fix. The runner now synthesises a deterministic fixture (fixed
seed, gradient + hard-edged subject + noise) rather than committing a binary
or depending on SDXL generating one first.

Both were defects that made the set unable to satisfy its own "all jobs
complete" criterion, not reshapes, so the "reshape only after a pass" rule
stands.

Five `generate` rows carried `"sampler": "er_sde"`. That sampler is on the
**Anima** menu only (`sampler.cpp`, `m["anima"]`); SDXL's `parse_sampler`
rejects it, and the burrow throws `invalid sampler 'er_sde' for SDXL models` —
classified ParamInvalid, which is terminal and never re-queued. Those five jobs
could not complete, so the set could never satisfy its own "all jobs complete"
criterion. The `sampler` key was dropped from those rows, which makes them take
SDXL's default; everything else about them (model, geometry, steps, seed, cfg,
prompt) is untouched. Hash above is post-correction.

This was a defect in the set, not a reshape, so it does not count as the
"reshape only after a pass" rule being broken.

**Worth knowing, because the rows are real prod traffic:** `plantMilk_hemp2`
and `xavier_v10` are genuine SDXL checkpoints, so prod really is receiving SDXL
requests carrying an Anima-only sampler. That points at the bot carrying a
user's sampler selection across a model-family switch. The user just sees the
job fail. Not a burrow bug — filed here because this set is where the evidence
surfaced.
