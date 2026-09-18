# Host preparation and LoRA acceptance

These manifests drive the actual daemon through its production WebSocket
protocol. They have not been run yet. They do not replace SDXL/video performance
acceptance.

`release_lora.ini` runs 28 requests across two workers. Installed source headers
were inspected for `papercut_sdxl` (340,460,964 tensor bytes, SDXL UNet keys),
`sd_xl_offset` (49,189,416 bytes, declared SDXL LoRA architecture), and
`Birisoba__ANIMA__epoch_20` (138,543,104 bytes, declared Anima LoRA architecture).
Cases cover clean weights before and after baking, different and negative
scales, reversed stack order, repeated identical stacks, and Anima baking.

`release_host_pressure.ini` runs 36 requests across two workers, alternating
three installed SDXL checkpoints, two LoRAs, JTP-3, background removal, and
upscaling. All checkpoint names also occur in the canonical workload manifest.
The synthetic input images are the existing production-protocol driver's
fixtures; every model operation uses actual weights and GPU execution.

To exercise capacity rather than merely warm caches, make a temporary copy of
the original daemon INI and apply only the three values in
`host_pressure_daemon_overrides.ini`. The resulting physical host domain is
32 GiB: 4 GiB image retention, 27 GiB video retention, and 1 GiB utility
retention. Leave the original INI intact. Start this local test copy cold.
This workload contains no video; it exercises borrowing unused video retention
capacity without changing any GPU policy or video restrictions.

Run the manifests using the existing driver:

    python3 tools/testset/run_testset.py --config tools/testset/release_lora.ini
    python3 tools/testset/run_testset.py --config tools/testset/release_host_pressure.ini

Retain the driver's results, selected manifest, output artifacts and scoped
logs. The existing driver checks output geometry, nonuniform images, terminal
success, placement/reservations and its CUDA corruption tripwires. The pressure configuration also captures `/api/v1/host_cache` once per second
and asserts the domain ceiling, expected limit and borrowing by pools 1 and 3.
Snapshots are retained as `host_capacity.jsonl`. Sampling does not prove that
no shorter violation occurred. Full host-domain acceptance additionally requires
verifying all of the following; completed outputs alone do not prove them:

- `domain_resident_bytes + domain_pending_bytes <= domain_limit_bytes` throughout.
- Physical domain limit remains exactly 34,359,738,368 bytes for the reduced copy.
- Image and utility pools exceed their individual retention targets while work
  progresses; forecasts remain bounded by their own retention target.
- Cache turnover and actual reclamation occur once the retained working set
  exceeds the total, rather than silently expanding the capacity.
- Repeated identical LoRA stacks reuse preparation, while different scales and
  orderings retain distinct representations. Correlate preparation/load logs
  and retained artifacts; nonuniform output alone does not prove this.
- No deferred preparation remains stuck after its required representation is
  published, after older work completes, or after cancellation releases a ticket.

Restore the original daemon configuration after this local pressure run. The
ordinary local targets remain those in `docs/REQUIREMENTS.md`.

A single preparation peak exceeding the entire configured host domain still
requires a reduced-peak representation. Concurrent jobs retaining prerequisites
while awaiting later preparation also need explicit evidence of forward
progress. These fixtures do not establish universal admission on their own.
