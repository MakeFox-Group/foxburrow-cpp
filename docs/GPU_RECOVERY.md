# Automatic GPU context recovery

Ordinary OOMs retain the existing eviction/retry path. Parameter errors do not
trigger GPU recreation. Sticky CUDA faults, the cuDNN CUDA-driver execution
failure, poisoned arena completions, and lost execution threads request a
supervised daemon restart. Three consecutive generic cuDNN/cuBLAS execution or
unknown CUDA launch failures on one physical card also escalate; a completed
GPU stage resets that card's streak. Hardware faults first run the existing
card-local allocation/free probe, now limited to three failed attempts. A probe
stuck inside the driver is bounded independently by the shutdown watcher.

A restart request is latched once for the process. Admission closes, existing
server shutdown cancels/releases work and disconnects clients, and GPU owners
are torn down normally. A watchdog remains active throughout server and native
teardown. The daemon exits with status 75 when teardown finishes or reaches its
deadline. The supervisor starts a fresh process, which rebuilds GPU contexts,
streams, library handles, allocator arenas and model residency from the INI.
The production unit already uses `Restart=on-failure` and a 20-second delay.
A manually launched daemon exits 75 and requires a supervising launcher.

This final step restarts the whole daemon, including healthy cards: libtorch
and the custom allocator retain process-owned CUDA resources that cannot be
safely reused after `cudaDeviceReset`. Per-card process isolation would be
needed to preserve healthy-card execution across a fatal-context replacement.
NVIDIA documents process termination/relaunch for illegal-address and related
context faults in its [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html).

Startup settings in `[defaults]`, with their defaults:

- `gpu_recovery_shutdown_seconds = 120`
- `gpu_recovery_probe_attempts = 3`
- `gpu_recovery_execution_failures = 3`

Each must be 1..3600. Offline probe wall-time limit is
`(gpu_recovery_probe_attempts + 1) * probe interval`, independent of CUDA calls.
The current hardware-fault probe interval is 30 seconds. No settings come from
environment variables. A hardware problem requiring an OS/driver reset may
remain broken after process recreation; the burrow does not reboot the host.

Validation pending: build, local fault/restart exercise, real post-restart
SDXL work, then production reconnect.
