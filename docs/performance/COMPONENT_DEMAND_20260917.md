# Component transfer demand pricing

Status: source implemented and independently reviewed; not yet built or measured.

The selector previously priced every cold consumer independently. Four SDXL
VAE decodes could each choose a smaller streamed decoder upload even though one
full resident upload would serve all four and their known later encoder stages.

The shared selector now captures the unfinished, current-attempt DAG once per
placement or claim. Component declarations contain immutable payload identity,
full resident upload bytes, branch upload bytes, and copy scope. A per-card
index excludes completed, cancelled, replaced, forbidden, pinned-elsewhere,
and already committed consumers. Committed streaming uploads cannot be avoided
by another stage's choice and do not earn reuse savings.

For matching uncommitted consumers, a streamed candidate includes the smaller
future movement of independent branch uploads or one full resident upload. A
resident candidate already pays that reusable upload. This is a marginal cohort
movement comparison, without a family penalty or a divisor applied to the
current stage's latency. Actual current-stage transfer and predicted future
movement remain separate telemetry fields.

A committed resident producer can supply an estimated remaining upload wait to
another exact-payload consumer. This removes a duplicate transfer price, never
an allocation charge. Only published physical allocation generations earn
shared-memory credit. If an upload estimate expires without publication, the
forecast stops providing credit; overdue transfers do not become fictional
zero-wait residents. Completion estimates include producer wait.

SDXL VAE is the first explicit demand producer. Full, encoder, and decoder byte
counts come from the actual prepared representation and are checked against
executable plan upload counts. Before dependency tensors exist, one branch
forward is a conservative minimum; future tiling is not invented. Executable
plans carry their actual forward count. A ready consumer with prior metadata
replay uses a cached per-card count summary, without rerunning planning: exact
when alternatives agree, otherwise the minimum across those real alternatives
and still explicitly labelled as a bound. Stages without a demand declaration
skip queue capture entirely. Other components without an explicit
declaration retain their existing stage-local pricing.

The forecast is advisory. An unassigned consumer eligible on several cards may
appear in each candidate's forecast; this does not promise its future placement,
continued component residency, or capacity. Card scoring never executes metadata
replay for blocked successors. Immutable per-stage byte declarations are cached,
and payload indexing occurs before alternative scoring.

New stage-plan fields: `demand_h2d_ms`, `producer_wait_ms`, `demand_consumers`, and
`demand_minimum_forward_bound`. Ordinary `transfer_ms` describes the current
candidate's separately priced movement. Acceptance must compare these predictions
with actual transfers, chosen resident/streamed plans, cohort throughput, and
request delivery using the real daemon workload. No new acceptance result is
claimed here.
