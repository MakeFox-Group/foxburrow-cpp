# Operator memory preparation

Status: source implementation in progress, unbuilt and untested. No operator
declaration is acceptance evidence until the full daemon workload exercises it.

The installed libtorch revision is
`cf30153c4c131c8164ee7798e5022d810682e2cb`. Native allocation layouts were inspected
at that revision. CMake now requires that revision and obtains its matching
CUTLASS headers (`da5e086dab31d63815acafdac9a9c5893b1c69e2`) for native template
metadata. Upgrading these libraries requires reviewing the allocation layouts.

`convolution_plan.cpp` selects a cuDNN backend executable before output and
workspace allocation. Plans retain the queried workspace size; execution uses
thread-local executable descriptors and requires a declared geometry. Native
NVFP4 plans similarly retain selected algorithm and scratch requirements.

`attention_plan.cpp` replaces the generic SDPA calls across model implementations.
It selects a native flash or efficient backend using metadata-only capability
checks. Flash storage includes exact LSE, RNG and split accumulators for the
device and geometry. The efficient plan obtains accumulator requirements from
the installed native kernel templates. Its `.cu` metadata helper launches no
kernels and allocates no device storage. Unsupported fused geometry has an
explicit math alternative with optional query tiling, floating-point
accumulation and declared score/softmax/output storage. Execution cannot switch
to an undeclared backend. Partial-attention flash LSE also requires a declaration.

Native fused attention preserves compatible strided tensor views, including KV
prefixes; it does not copy all preceding tokens on every decoder iteration.
Plans that permit input normalization include a geometry-derived copy bound.
Leaf plans can disallow normalization when their producer layout establishes
that no copy is needed. Leaf lifetimes must include retained partial-attention
LSE outputs and overlapping attention callers; the operator workspace alone
does not describe an entire model layer.

`reduction_plan.cu` queries native reduction configuration and uses that same
configuration through the installed reduction implementation. LoRA preparation
uses a Meta-only allocation trace of the same reconstruction code, with upfront
physical host reservations and bounded concurrent scratch. Its initializer runs
before worker creation. Library BLAS scratch remains a separate accounting item.

Caption jobs now have a CPU preparation stage. It loads a shared immutable VLM
master, decodes/resizes/normalizes image pixels and prepares the actual prompt
and sequence geometry. The GPU stage receives prepared BF16 pixels through the
stage bus, holds the prepared master and consumes the sequence. Old raw-image
caption execution entrypoints are removed. Exact KV bytes are available; VLM
weights, vision/decoder lifetimes, sampling/reduction workspaces and remaining
CPU position construction still need full declarations. Caption admission
remains explicitly incomplete until those declarations are integrated.

Remaining integration includes all family leaf plans, compatible convolution
strides, auxiliary stages, custom attention workspaces, and cold startup
warmups. The scheduler must cache immutable preparation while scoring current
physical capacity, residency and competing work at dispatch. Production CPUs
are substantially slower than the development host; avoid repeated full graph
enumeration, metadata queries and per-token copies on their hot paths.
