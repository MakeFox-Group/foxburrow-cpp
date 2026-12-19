# Access and operations

Access verified 2026-09-13; process state rechecked at 05:48 America/Chicago.
Recheck before acting; checkout revisions do not establish the running executable.

Current local testing, September 17: the original `conf/foxburrow.ini` keeps
its owner-requested `0.0.0.0` listener. Isolated validation uses a separate
temporary INI with a loopback listener. Do not change or recreate the original
INI to isolate a test. The loopback instructions in the dated September 13
observations below describe that historical maintenance window. On September 18 at 11:17 CDT, the owner directed ending marginal performance
work and wrapping up for useful operation. The local system service was restored
with this unchanged original INI; the temporary maintenance Restart=no override
was removed, restoring Restart=on-failure. HTTP status was reachable through
10.0.2.216:15888 with all five logical lanes healthy. This does not certify the
remaining performance checklist or establish a production bot connection.
Dated maintenance instructions below are historical, not current listener policy.

## Authorization

Local test-bot and local burrow restarts are authorized. All other hosts and
production MariaDB are read-only until specifically authorized. All workload
tests run locally, after substantial implementation batches. No remote builds,
configuration changes, deployments, database writes, or restarts are authorized.

## Hosts

SSH uses `makefoxbot` with the existing local SSH key authentication. Use the
addresses below; do not assume the hostnames resolve. The established key is
`~/.ssh/id_ed25519`; never copy key material or credentials into this repository.

| Host | Address | Executable | Config | Live log (symlink to the live segment) |
| --- | --- | --- | --- | --- |
| glucose | local | `/home/makefoxbot/dev/foxburrow-cpp/build/foxburrowd` | `/home/makefoxbot/dev/foxburrow-cpp/conf/foxburrow.ini` | `/home/makefoxbot/dev/foxburrow-cpp/logs/foxburrowd.log` |
| maltose | `10.0.2.192` | `/usr/foxburrow/bin/foxburrowd` | `/usr/foxburrow/conf/settings.ini` | `/usr/foxburrow/logs/foxburrowd.log` |
| sucrose | `10.0.2.219` | `/home/makefoxbot/foxburrow-cpp/build/foxburrowd` | `/home/makefoxbot/foxburrow-cpp/conf/settings.ini` | `/home/makefoxbot/foxburrow-cpp/logs/foxburrowd.log` |
| carbohydrate | `10.0.2.30` | `/home/makefoxbot/foxburrow-cpp/build/foxburrowd` | `/home/makefoxbot/foxburrow-cpp/conf/foxburrow.ini` | `/home/makefoxbot/foxburrow-cpp/logs/foxburrowd.log` |
| lactose | `10.0.2.213` | unverified | unverified | unverified |

All four reachable burrows use `foxburrow.service`. Remote source checkouts
are `/home/makefoxbot/foxburrow-cpp`; all three reachable remote checkouts
reported `1de9a24`. Maltose runs an installed binary outside that checkout.
Lactose returned `No route to host`; historical paths must not be treated as
verified. Its 5080 was moved into glucose, which now serves a 5080 and 5090.

The live log is a symlink to the live segment. The engine writes its own log
(`[server] log_dir`, default `logs/` under the working directory):
`foxburrowd-<RUN>-<SEQ>.log` segments, RUN the process start in UTC and SEQ
from 0001 within the run, each opening with a header line (pid, host,
executable and its mtime, the previous segment) and each closed one ending with
the name of its successor. A segment closes at a 32nd of `log_keep_gib`
(default 8 GiB, so 256 MiB) and the oldest closed segments are removed past the
budget (`[log] reaped ...` lines, then a `[log] cache ...` total); 0 keeps everything. `foxburrowd.crash.log` sits
beside them and is never rotated or removed. `GET /api/v1/status` has a `log`
object (run, live segment, kept bytes, lost lines). Read a run or a window with
`tools/testset/daemon_log.py` (`run`, `mark`, `since`), never by byte offsets
into the symlink. A plain `foxburrowd.log` from an older engine is renamed to
`foxburrowd-legacy-<mtime>.log` at the first start and kept.

Use `systemctl show foxburrow -p MainPID -p ExecMainStartTimestamp -p ExecStart`
and `/proc/<pid>/exe`, `/proc/<pid>/fd/1` to verify execution and log locations.
At observation glucose had started at 03:56:12 September 13, sucrose at
21:10:06 September 12, maltose at 21:48:14 September 8, and carbohydrate at
21:42:09 September 8 (all CDT).

## Database and bot

MariaDB is on carbohydrate, `10.0.2.30`. Production database: `makefoxbot`;
test database: `makefoxbot_test`. Local test-bot repository:
`/home/makefoxbot/dev/bot`. Its `conf/settings.ini` contains the `[mysql]`
connection settings (`server`, `database`, `username`, `password`). Read them
without printing secrets. Authenticated MariaDB access over SSH to carbohydrate
is verified. Passwordless `sudo mariadb` fails authentication; do not rely on it.
Do not copy credentials into commands recorded in documentation or into Git.

For production reads, the verified credential source is carbohydrate's
`/home/makefoxbot/bot/conf/settings.ini`, section `[mysql]`. The local development
bot credentials do not necessarily grant production access. Read without
printing secrets. A mode-0600 anonymous client option file passed through
`/proc/self/fd/<fd>` and `pass_fds` permits authenticated bounded MariaDB reads
without environment settings or a persistent remote credential file. Quote
option values correctly, including embedded backslashes and double quotes.

Before querying large tables, inspect indexes and schema. Use short, bounded
queries and `SET STATEMENT max_statement_time=5 FOR SELECT ...`. Production
reads must not become long-running blockers of partition maintenance or writes.
Never select prompts or result blobs when stage metadata answers the question.

Verified `queue_stages` indexes: `idx_queue(queue_id)`,
`idx_gpu_started(gpu_uuid, started_at)`, `idx_stage_started(stage, started_at)`,
`idx_started(started_at)`. `queue` has a primary key on `id` and indexes on
`date_added`, `(worker,id)`, and `(model,id)`, among others.

Stage records contain duration, wall start, load time, co-residency overlap,
VRAM-wait, allocation time, H2D bytes, GPU identity, and energy. These are
different measurements with overlapping intervals; do not sum overlays as
independent durations. The runner currently reports duration as wall minus
component loads, so it includes allocator stalls.

## Observation and testing

Logs append across boots and carry time-of-day without a date. Scope historical
observations to a known boot and date before counting. Read complete event
windows around located failures. Avoid frequent GPU-driver probes; prefer
existing emitted metrics so observation does not inject driver contention.

The local production-shaped workload suite is `tools/testset/run_testset.py`,
with frozen fixtures and its instructions in `tools/testset/README.md`.
`tools/vmm_check.cpp` tests space-level mechanisms, not the full daemon.
The VMM suite passed locally on both devices on September 13 at 04:46 CDT.
The workload harness has been rewritten; current results are recorded in
VRAM_REDESIGN.md. Test only locally and after a substantial batch.

During the current validation, the local INI listener is `127.0.0.1` instead of
its previous `0.0.0.0`. Preserve loopback isolation while testing: the old local
service was accepting live network jobs. Historical builds re-raised SIGTERM
through the fatal reporter; those old FATAL blocks do not by themselves prove
a GPU fault. The September14 replacement routes SIGTERM/SIGINT through a
normal-thread shutdown coordinator that closes admission, cancels queued work
and drains execution. Validate that path on the newly built local daemon.


## Current process checkpoint — September 13, 05:48 CDT

- Glucose: local service running build 97b1e66, PID 154595, started 05:48:20.
  Native CUDA device 0 is the 5090 with three execution lanes; device 1 is the
  5080 with one. INI UUID selection preserves native ordinals. Listener remains
  loopback-only for testing.
- Maltose: SSH reachable; no foxburrowd process. System and user foxburrow
  units report inactive. The system unit is disabled. Last daemon log append
  is 04:31:01, ending with SIGTERM sent by PID 1, UID 0; no GPU stage was in
  flight. This is evidence of a service stop, not an allocator crash. The host
  itself has been up since August 25. Journal entries were unavailable to the
  SSH user. No restart or other remote change was performed.
- Sucrose: active, PID 403182, unchanged September 12 start time.
- Carbohydrate: active, PID 876914, unchanged September 8 start time.
- Lactose: still returns `No route to host`.

Maltose does not have `rg`; use available read-only tools there. Its daemon log
is approximately 2.94 GB: bound tail windows rather than repeatedly scanning it.


Local update at 06:01 CDT: the third mixed workload failed and its scoped report
was saved; glucose's local service was stopped for the next build and exclusive
checks. The 05:48 PID above is historical. Preserve the loopback listener.

## Local maintenance, September 13 06:26 CDT

A client start during linking triggered four automatic EXEC-failure restarts
(permission denied / missing binary). PID 176634 started after the link finished
and was stopped with SIGTERM at 06:26:30; systemd confirmed successful deactivation
at 06:26:36. Current state: inactive/dead, MainPID=0, no queued systemd jobs.

Temporary local runtime drop-in:
`/run/systemd/system/foxburrow.service.d/90-local-maintenance.conf` sets
`[Service] Restart=no`. This prevents automatic restart during ongoing builds and
exclusive GPU checks. Remove that specific drop-in and daemon-reload when normal
service recovery is deliberately restored. Do not remove unrelated overrides.
No remote service has been modified. Preserve the loopback listener.

Local tagging configuration, 2026-10-08: tagging is pin-or-nothing since the
tagger rebuild (REQUIREMENTS 40), so the 5090's section pins JTP-3
(`pinned = JTP-3`): 956 MiB of weights and 565 MiB of working memory are held
on that card for the life of the process, and tag jobs run on its tagger lane.
The 5080 is not a tagging card and must not be made one: tried on the same
day, the reservation pushed LTX on that 16 GiB card from resident to streamed
(16-20 s against 10-13 s). Whether glucose tags at all, and on which card, is
the owner's decision and was still open when this was written. A burrow whose
INI pins no tagger serves no tags on a build from f7cb0886 on (maltose's pin
is commented out; carbohydrate's burrow pins JTP-3 on its dedicated card).

Local restoration configuration, 2026-09-14: the 5090 permits tag/tagging
for the requested JTP-3 workload; the 5080 tagging prohibition remains. Both
cards retain their existing family prohibitions and lane counts. Local INI
sets [defaults] nvenc_max_width and nvenc_max_height for persistent encoder
initialization: 2112x2112 since 2026-11-23 (the default too), the largest
edge a video can be encoded at. 4096x4096 before cost each video card about
634 MiB of its budget. [defaults] nvenc_min_width and nvenc_min_height
(256x256, the default, since 2026-12-16) are the smallest video made: a
smaller one is refused when the job is taken, as an invalid request, before
it renders (below NVENC's own minimum it used to fail at the encoder after
its whole render). makefoxsrv refuses the same floor at admission. Automatic service restarting remains disabled during
validation. Encoder pool reuse and late-allocation behavior still need real
workload evidence.

## Optional local kernel timing collection

For a bounded diagnostic run, set `[server] kernel_profile_path` to a local
TSV output path in the test INI. Empty (the default) disables collection.
The native CUPTI subscriber records concurrent kernel activity without
removing residency or allocation diagnostics. Drained shutdown writes
per-device/kernel counts, summed and maximum durations, first/last timestamps,
and collection-loss counters. Kernel times overlap under concurrency; their
sum is not job wall time. Profiling adds overhead, so use a subsequent run
with the setting empty for acceptance measurements. Buffer pools are bounded
and initialized before the GPU budget seal. The installed Nsight2026.1 client
cannot share this subscriber even when the burrow permits multiple subscribers.


September 18 return-to-service check: local service PID 2158426 remains healthy
with zero restarts. Production host 10.0.2.30 reaches Glucose status with HTTP
200, but production workers row 43 (Glucose) has enabled=0 and online=0. This
explains absent production traffic. Read-only observation only; enabling the
remote worker requires specific owner authorization under the remote boundary.

September 18 11:26 CDT: slot-report correction deployed, PID 2168865. Production
bot reconnected and recorded main_lane=5/5, SDXL=4/4, Anima=1/1, H3=1/1,
LTX=2/2. Existing local INI edited under explicit owner direction: 5090 SDXL
cap three, Anima one, shared video one; 5080 standalone upscale/bgremove denied
so it serves SDXL/LTX. Under current capability derivation, denying ESRGAN also
removes 5080 SDXL-hires advertisement; the 5090 still advertises three hires
slots. INI SHA256 now 71ce9cc0d5853f61a3fee0694efecffa7a1cdd5dcebaae494128c343f3cc8398.

September 18 family-policy follow-up: owner restored upscaling on the 5080;
its live readiness again includes SDXL-hires. The 5090 now explicitly configures
max_parallel = sdxl:3, ltx:1, h3:1, anima:1, video:1, image_families:1.
Image-family mixing is checked at readiness and under the admission lock using
whole-job reservations. Mixed workload 130bc3686c38472db22623342d3caf5a produced
all five outputs; complete service-log audit found no generation-family overlap.
The older INI hashes above are historical after these owner-directed edits.

September 18 H3 corruption correction: local H3 section now exactly matches
Sucrose (sage3=true, NVFP4 AWQ text encoder), with identical compiled H3 defaults.
SHA256 checks confirm six active model/tokenizer files match Sucrose byte-for-byte.
The corrupted job already requested NVFP4 explicitly; the actual defect was
full-frame VAE decoding changing length-normalized positional geometry. The
resource planner now retains required 256px decoder windows and runtime rejects
invalid larger full-frame plans. Build a409b5b8 deployed; exact production replay
32f843e802e1474880050d4ea3ee386a produced clean inspected frames. Corrected output
is retained at /tmp/h3-corruption-replay/32f843e802e1474880050d4ea3ee386a/results/.
No production record or delivered attachment was replaced.
