# Queue-backed work accounting

Owner scope, October 16, 2026: use the existing queue_stages table with a required
queue_id. Direct tagging is excluded. Do not introduce lifecycle tables, outcome
columns or disconnect replay. Outcome comes from the existing queue state and
error records. Idle-host electricity is outside this work ledger.

Execution attempts now record timing on normal completion and exception unwind.
CPU decomposition, placement preparation and the residual work of CPU preparation
stages are recorded too. Nested loads retain their actual start/end boundaries;
exclusive duration and energy use the real uncovered intervals, not shifted
synthetic windows. LoRA stacks share their measured interval by delta-byte share.
A fused GPU batch divides its energy across members, including component loads,
while each member retains the latency it experienced. GPU energy division follows
execution start/end boundaries between power samples. CPU history remains available
when the same stage ID transitions from preparation to GPU execution or retries.

The bot consumes explicit duration_ms and retains queue-backed timing after the
live item retires. Its per-worker submission tracking excludes broadcasts belonging
to other bot clients. No DDL is required. Deploy the bot duration consumer before
the daemon: older consumers recompute duration from the real bounding timestamps
and would count nested duration again.

Energy is still an attribution estimate. GPU power is sampled and interpolated;
CPU package energy is apportioned using registered thread activity. Missing meter
coverage is not proof of zero work. This change does not reconstruct historical
work, add a wall-power meter, or change how users are charged.

Validation, October 16, 2026:

- Bot Release build passed. Ten existing NuGet advisory warnings remain for
  ImageSharp 3.1.12; there were no compiler errors. The test bot was restarted
  and its worker welcome/inventory exchange verified. Bot code review completed.
- The final foxburrowd build passed, including the stage-bus tripwire. The local
  service was restarted after its active job finished; five lanes and bot
  WebSocket reconnection were verified.
- Four concurrent SDXL jobs passed the existing real-protocol workload runner,
  with no tripwires or reservation/status assertion failures. Their 47 timing
  rows all had nonnegative exclusive duration bounded by their actual span.
  Six rows excluded nested work; 20 carried GPU energy and 24 carried CPU energy.
  Three concurrent denoise rows each received about 2.8 kJ over 15.7 seconds,
  consistent with dividing the shared card's energy rather than charging each
  the whole card. Evidence: /tmp/stage-accounting-sdxl/9d2c74b80cec4b5d9532de1d24886e79.
- A focused local protocol check received both the cancelled terminal event and
  the cancelled attempt's nonzero DENOISE_BASE duration/energy, then completed
  another real SDXL job. Evidence: /tmp/stage-accounting-cancel-focused.
  This verifies unwind accounting, not cancellation inside a particular kernel.
- The broader existing lifecycle harness did not pass: its second connection
  replayed earlier TEXT_ENCODE notifications and its ordering assertion treated
  those as a later stage. That result is retained under
  /tmp/stage-accounting-lifecycle/d4a4ed7023094bd3b6fda65e8a062033. The focused
  check used one connection and waited for the actual terminal and timing rows.

These checks do not establish every model's accounting or a full end-to-end
queue_stages database write: workload IDs were nonnumeric and intentionally
excluded from bot persistence. No production bot deployment, schema change or
remote restart has been performed. The local shared burrow is running the change;
other burrows still need a coordinated update after the bot consumer is deployed.
