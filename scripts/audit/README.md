# scripts/audit/ — executable AUDIT.md test suite

One test script per AUDIT.md row. Each script independently verifies
the spec behavior end-to-end (running daemon required for most), then
exits with a status code the master harness reads.

## Layout

```
audit/
├── README.md              ← this file
├── lib_common.sh          ← shared helpers (poll, hash, count_grep, …)
├── run_audit.sh           ← master runner
└── tests/
    ├── test_1_1_gpu_class.sh
    ├── test_1_2_typed_hierarchies.sh
    ├── …
    └── test_17_4_trt_removed.sh
```

## Exit-code convention

| Code | Meaning                  | Use when                                              |
|-----:|--------------------------|-------------------------------------------------------|
|    0 | **PASS**                 | spec behavior observed end-to-end                     |
|    1 | **MAJOR MASSIVE FUCKUP** | spec behavior demonstrably broken; row needs rewrite  |
|    2 | **UNVERIFIED**           | couldn't be tested (bot stale, model already warm, …) |
|    3 | **PARTIAL**              | code present but didn't cover the spec intent         |

The harness rolls these into the canonical AUDIT roll-up table you can
paste into `docs/redesign/AUDIT.md`.

The aggregate exits 0 only when every selected test passes. A failure or an
unexpected child status (including a crash or missing executable) makes the
aggregate exit 1. Otherwise any unverified test makes it exit 2; a run with
partial checks and no unverified tests exits 3. Selecting no tests exits 2.

## Usage

Run everything:
```bash
./scripts/audit/run_audit.sh
```

Run specific rows or a section:
```bash
./scripts/audit/run_audit.sh 1.1 8.1            # specific ids
./scripts/audit/run_audit.sh '^5\.'              # all §5.x
./scripts/audit/run_audit.sh '^(11|12|17)\.'    # several sections
```

## Pre-conditions

- Daemon running on `$FOXBURROW_PORT` (default 15888). Start with:
  ```bash
  ~/dev/foxburrow-cpp/build/foxburrowd --config ~/dev/foxburrow-cpp/foxburrow.ini &
  ```
- The daemon writes its own log (`logs/foxburrowd.log`, the symlink to the live
  segment, relative to its working directory). Several tests read what it wrote
  during the test (OOM cascades, BlockPrefetcher engagement, stage-execution
  events) through `log_mark` / `log_since` (lib_common.sh), across segments.
- For full coverage you also need `python3` (stdlib only — no PIL or
  external deps) and `curl`.

## Adding a new test

1. Drop `tests/test_<sec>_<row>_<slug>.sh` (e.g. `test_8_4_recovery_probe.sh`).
2. `source "$(dirname "$0")/../lib_common.sh"` at the top.
3. End with one of `pass`, `flunk`, `skip`, `mixed` from `lib_common.sh`.
4. `chmod +x`.

`run_audit.sh` auto-discovers any `test_*.sh` under `tests/`.

## Helpers in lib_common.sh

| Helper                          | Purpose                                                  |
|---------------------------------|----------------------------------------------------------|
| `ensure_daemon`                 | flunks if daemon isn't responding                        |
| `get_json <path> [field]`       | curl GET `${BASE}/<path>` + optional Python field pick   |
| `post_sync <kind> <q> [body]`   | POST sync; returns `<code> <bytes> <md5> <out-path>`     |
| `count_grep <re> <file>`        | safe int — replaces `grep -c \|\| echo 0` (newline bug)  |
| `require_file <path>`           | pass-or-flunk file existence                             |
| `require_grep <re> <file>`      | pass-or-flunk regex match (use unescaped `\|` carefully) |
| `daemon_log`                    | returns the log path (`logs/foxburrowd.log`)             |
| `log_mark` / `log_since MARK`   | what the daemon wrote after a mark, across segments      |
| `pass`/`flunk`/`skip`/`mixed`   | exit with status + colored output                        |

## Known framework gotchas (paid for in the first round)

- `grep -c X || echo 0` produces `"0\n0"` when grep returns 0 matches
  with exit 1, breaking `[ -gt 0 ]` numeric tests silently. **Use
  `count_grep` instead.** This bug let row 8.1 (the OOM/GpuOffline
  spec violation) slip through as PASS before the fix.
- `require_grep "a\\|b" file` interprets `\|` as a LITERAL pipe to
  `grep -E`, not alternation. Use `grep -qE 'a|b' file || flunk ...`
  instead.
- Cold-vs-warm tests need either a freshly-restarted daemon or a model
  that's never been loaded; otherwise the second run is also warm and
  the test should `skip` not `flunk`.

## Re-validation cadence

Re-run after **any** change to:
- daemon source under `src/` or `include/`
- `conf/foxburrow.ini.example`
- bot source under `bot/src/makefoxsrv/cs/`
- spec docs (`docs/redesign/EXPECTATIONS.md`, `PLAN.md`, `COMPONENTS.md`)

A PR that touches any of the above should include `run_audit.sh` output
in its description.
