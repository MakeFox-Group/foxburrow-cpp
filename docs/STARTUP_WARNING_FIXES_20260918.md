# Startup and protocol warnings — September 18, 2026

The obsolete main-thread pre-warm attempted managed convolution before an arena
existed. Remove that path and its obsolete configuration fields. Mandatory runner
initialization still creates library handles, workspaces and representative
operations on both default and lane streams before the physical boot budget is
sealed. The original production INI is unchanged.

The stage residual report counted cached execution-pool backing as live tensor
ownership. Same-stream tensor release marks a pool block non-live and reusable
without returning its physical backing. The report now checks that ownership
flag. Physical reservations, completion fences and live-allocation warnings
are unchanged; cached bytes are not incorrectly treated as a tensor leak.

makefoxsrv explicitly recognizes `submitted` as a nonterminal push acknowledgment.
It leaves result waiters intact. Source changes and local integration are
allowed; the production bot must not be deployed or restarted for this work.

## Validation

Both builds passed. Local actual-worker integration run
`20260919-003921-7759003` passed generation, image persistence, ten timing rows
(eight with GPU timings), stale cancellation protection, current cancellation,
and eight direct-tag pushes. Each direct push returned 74 tags. This used the
isolated local database and loopback daemon, without Telegram delivery.

Daemon log: zero pre-warm failures, zero stage-retention warnings, zero execution
errors. Bot log: zero unknown submitted frames. Original INI SHA256 remains
`6b02470aa6b6eb8b9a9892a6aa3d8d6f40b9e9a88206884521d5df431a37ebc1`.

Production burrow restored at 19:40:04 as PID 2624510, all five lanes healthy,
zero restarts. Twelve production tags completed by 19:41:08 without pre-warm
or retention warnings. Production bot source was pushed but its deployment
and process remain unchanged, so its existing acknowledgment message remains.

## NVIDIA warning: reproduced and identified, not eliminated

Plain `cuInit(0)` succeeds without the warning. A standalone program that calls
`cuptiSubscribe_v2`, enables the `cuModuleLoad` callback, then calls `cuInit(0)`
reproduces one warning per GPU while every API returns success. Initializing
CUDA before subscription does not avoid it. No burrow code, workload or tensor
allocation is required for this reproduction.

A diagnostic ioctl wrapper on that standalone program observes RM command
`0x20800407` returning `0x56`. NVIDIA defines that command as
`NV2080_CTRL_CMD_TIMER_SET_GR_TICK_FREQ` and the status as `NV_ERR_NOT_SUPPORTED`.
The reference counter logs its failed state change when that timer callback
rejects the request. This is CUPTI initialization requesting an unsupported
GPU timer frequency, not a failed video kernel or Xid memory fault.

The installed CUPTI callback subscription API provides no supported switch for
this timer request. Keep module-residency/allocation instrumentation: removing
it to silence a vendor message would weaken native-memory safety. No driver
patch, kernel-log filtering, vendor-library interposition in production, or
system upgrade was performed. This vendor warning remains unresolved.
Temporary kernel tracing setup was removed; the kernel refused probes on the
NVIDIA notrace function, so identification used the isolated ioctl diagnostic.

References:
- [NVIDIA reference counter](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/595.71.05/src/nvidia/src/lib/ref_count.c)
- [NVIDIA timer control](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/595.71.05/src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080tmr.h)
- [CUPTI callback API](https://docs.nvidia.com/cupti/api/group__CUPTI__CALLBACK__API.html)
