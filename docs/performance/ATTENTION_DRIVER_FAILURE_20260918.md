# Native attention driver failure, September 18

First observed failure: 13:57:55, production job 32454626, SDXL 768x1024,
20 steps, four CLIP chunks (cross-attention key length 308). The following
request 32455136 later exhausted five bot retries with the same failure.

Driver logs preceding cuDNN failure:

```
Returning 2 (CUDA_ERROR_OUT_OF_MEMORY) from cuKernelGetFunction
Function cudnn_generated_fort_native_sdpa_sm80_flash_fprop_wmma_f16_knob_1_128x64x64_4x1x1_cga1x1x1_kernel0_0 is not loaded, cannot launch
Returning 999 (CUDA_ERROR_UNKNOWN) from cuLaunchKernelEx
managed attention execution: CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER
```

Failure-time diagnostics: driver-free 1 MiB, arena committed 29278 MiB,
stock allocator 32 MiB. Prior native-code inventory recorded 4106 libraries,
71870 modules and 1312 library unloads. This is evidence of driver code-loading
exhaustion; no Xid was found in the checked kernel journal. It is not a request
geometry rejection or proof that the user's prompt is invalid.

The native cuDNN attention implementation was removed completely. Its zero
reported operation workspace did not account for dynamic executable memory.
Managed Flash/Efficient/Math attention remains selected before stage admission.
Specific cuDNN driver-execution failures now conservatively require local card
restart and report capacity on the wire to avoid consuming user retry budgets.

NVIDIA documents on-demand runtime compilation separately from graph execution
workspace in its [graph API guide](https://docs.nvidia.com/deeplearning/cudnn/v1.23.0/developer/graph-api.html).
This supports the distinction; the incident diagnosis comes from the local logs.

Build db9ffbf7 passed. Isolated daemon replayed the two production prompts,
models, seeds, base dimensions and sampling parameters three times each with
three concurrent clients, including hires stages. All six outputs decoded at
the expected dimensions, with nonuniform pixels and no logged tripwires.
Request wall times were 6.515–11.218 seconds, including hires. This is incident
recovery evidence, not a performance-goal or sustained-load pass.

Run: `7a696b6390cc4e998a7a23d8de2e1928`. Sanitized results are recorded in
`ATTENTION_DRIVER_REPLAY_20260918.json`; private request payloads and output
artifacts remain under `/tmp/foxburrow-driver-recovery/`.

The harness overall summary remains failed because its outdated slot assertion
requires capability-group equality with readiness unions, ignoring configured
per-family limits. Six output validations passed; that distinction is retained.
Two earlier client runs stopped on fixture expected-dimension metadata; the
768px request's 1.875x hires width rounds to 1472 (64px geometry), not 1440.
Neither preliminary run logged a GPU execution failure.

The isolated daemon shut down cleanly before restarting the normal systemd
service with the unchanged original INI and 0.0.0.0:15888 binding.

Production bot reconnected at 14:31:20. Service PID 2362074 reported zero
restarts and healthy GPU lanes; production tagging completed at 14:31:29,
14:31:35 and 14:31:38. Sustained production generation remains a monitoring
obligation, not established by these immediate checks. The background log
collector uses a 1800-second INI interval; it records local and production-bot
logs but does not automatically remediate or send alerts.
