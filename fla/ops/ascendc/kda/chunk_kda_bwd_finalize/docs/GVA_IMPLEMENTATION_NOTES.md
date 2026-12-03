# GVA first correctness implementation

This implements the supplied V1 design's single-lane correctness candidate on
arch22. It does not claim A5 GVA support or performance acceptance.

HK and HV are read from q/k and v independently. Host requires HQ=HK>0,
HV divisible by HK, ratio 1–16. R=1 retains the 88-byte arch22 ABI and
keys 101/102. R>1 selects only key 103 with a separate 112-byte payload:
legacy mathematical fields followed by HK, ratio and accumulation offset.

GVA uses `min(platform AIC count, HK * canonical chunks)` MIX groups.
If the compiled platform object reports zero AICs on arch22, Host resolves the
count through `PlatformAscendCManager`, following the existing recompute Host
pattern. An unresolved GVA count is an explicit error; GVA must not silently
fall back to a single AIC. This correction does not change R=1 dispatch.
Single lane refers to the owner lane inside each MIX group, not the number of
active AIC groups on the device. Many groups execute independent tasks in parallel.

An owner core processes grid-stride `(hk, canonical_chunk)` tasks. It visits
`hv=hk*ratio+r` in ascending r order, using the existing mathematical stages
for each head. Only lane 0 executes arithmetic; lane 1 performs the existing
absent-owner handshakes. Each inner call contains exactly one work item, so it
does not prefetch or overlap a different hk, chunk or value head. Its Stage12
global barrier is suppressed; Stage12 runs once after all group tasks finish.

All value/state/gate tensors retain HV addressing. Only q/k/rstd addressing maps
the token to HK. The non-compact mathematical route is used for GVA, with
per-head normalization suppressed. Stage9 first consumes the individual q
contribution for gate math, then sends unrounded FP32 dq to the core scratch.
Stage11 first finishes value-specific gate/parameter math, then sends unrounded
FP32 dk. Neither stage stores a per-HV q/k gradient output.

Scratch contains two `[64,128]` FP32 arrays per active core (65536 bytes).
The first value head overwrites each active row; later heads read/add/write
in fixed order. Transfers wait for completion before the next head can reuse
the arrays. After all r, AIV0 reads 16 rows at a time, applies optional L2 norm
backward using HK inputs, converts once to BF16 and writes HK-shaped outputs.
Final writeback uses a separate 40 KiB UB phase after all prior UB readers retire.

Legacy mathematical per-core workspace is unchanged (2 MiB); parameter partials
remain per HV/chunk and are reduced in canonical chunk order. Thus workspace is
`cores*(2097152+65536) + chunks*HV*136*4 + system`. No complete Q/K repeat,
full per-HV dq/dk intermediate, or floating atomic accumulation is allocated.
Bounded parameter-partial fallback for unusually large inputs is not yet
implemented; this remains an open design requirement beyond the model cases.

The Stable ABI allocates dq/dk from q shape and dv/db/dg from v/value shape,
permuting each according to the requested output layout. Public signatures
remain unchanged. A5 GVA remains explicitly rejected pending its own kernel;
legacy A5 R=1 shape processing is unchanged.

Validation order: build consistency → R=1 control → R=2 minimal → norms/tails/
odd ratios/packed/layouts → 200 small accuracy cases across fixed seed rounds →
determinism → sanitizer and measured temporary memory → msprof M0/M1.
Failures are recorded and repaired before expanding to the next gate.
