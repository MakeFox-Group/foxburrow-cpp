# Stage output fingerprints

Set `[server] stage_output_fingerprints = true` in the selected INI before
starting the daemon. The default is false. This diagnostic applies to outputs
published during GPU stage execution; it does not inspect prompts or CPU
preparation payloads.

At boot, after the shared host domain is configured, one 64 KiB staging slab
per GPU lane is reserved and physically charged to that domain. SHA256 contexts
are also created before workers start. Insufficient capacity fails startup;
there is no diagnostic capacity override.

Each `[stage-fingerprint]` record identifies the job, attempt, stage, operation,
output slot, lane, device, dtype, shape and strides. `sha256` covers only exact
logical row-major tensor payload bytes, preserving dtype bit patterns. Compare
matching slots and geometry across repeated, resident and streamed executions.
In particular, Anima initial latent, text conditioning, denoised latent and
VAE decoded outputs establish the first differing stage. Equality is byte
identity, not an image-quality assessment.

Publication fingerprints execute before the output becomes visible, outside
bus locks, on the publishing thread. GPU copies use that tensor's producing
current stream and synchronize each bounded chunk before hashing. CPU outputs
first synchronize the current producing stream, including temporary stream guards. Noncontiguous dense views use bounded
physical-span copies and hash selected logical elements on the CPU; gaps are
not hashed. Empty tensors have the SHA256 of an empty payload. No output owner
is retained after publication, and no GPU allocation or full-size host tensor
copy is introduced.

Quantized, sparse, conjugate, negative-bit and negative-stride views explicitly
report an unsupported status without a digest. These are not expected stage
outputs for the active Anima path. Diagnostic copy or digest errors fail the
stage instead of publishing a misleading hash.

The synchronous D2H observations change stage timings. Runs with this option
must not be used as performance acceptance evidence. The feature is source
implemented; actual stage comparison and strided-output execution validation
remain pending the consolidated build and real workloads.
