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

Validation: development builds and focused real-protocol execution are in progress.
No production deployment, schema change or remote restart has been performed.
