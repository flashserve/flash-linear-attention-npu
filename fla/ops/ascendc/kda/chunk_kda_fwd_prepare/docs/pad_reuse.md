# C64 small-KV public forward padding route

The public `npu_chunk_kda_fwd` wrapper selects this route on A2/A3 for
K/V=60/60 or 100/100 when the input matches the measured C64, preactivated
per-K gate, in-kernel Q/K norm scenario. It calls the existing V2
Prepare → FwdH → Finalize chain once at physical K/V=64/64 or 128/128.
K/V=64/64, 64/32, 128/128 and 256/256 retain their native public route.
The shared `ChunkFwdH` FP32 general path under `gdn/chunk_gdn_fwd/chunk_fwd_h`
is a required forward dependency for these KDA calls. The reproducible A2
package therefore includes Prepare, FwdH, Finalize and `ChunkFwdH`.

## Logical contract

| Item | Physical value and public boundary |
| --- | --- |
| Q, K, V | Zero-extend the last dimension. For BF16 K/V=100, convert Q/K/V to FP32 before the physical call so the K128 BF16 low-precision cache path is not substituted for the logical FP32 cache contract. FP16 and FP32 are never converted to BF16. |
| Preactivated per-K `g` | Zero in each added K channel. Its cumulative gate is zero in those channels, while valid channels are unchanged. |
| Initial state | Copy the caller's FP32 K-first `[sequence, head, K, V]` state, including any nonzero entries, to the top-left block of a zero FP32 physical state. |
| `beta`, `epsilon`, `scale` | Pass unchanged. `scale` is based on logical K and is applied once by Prepare. Padding leaves the Q/K norm and reciprocal standard deviation unchanged. |
| `o`, `ht`, `h`, `v_new` | Crop to logical V or K/V. BF16 K/V=100 output `o` is cast back to BF16. State remains FP32. The existing update-before-output order is retained. |
| `gk`, `w`, `qg`, `kg` | Crop K. `u` crops V. `Aqk` and `Akk` have temporal axes and retain their physical shape. Recompute mode retains the original absent-cache mask. |
| Caller-owned `q_hat_out`, `k_hat_out` | Allocate physical FP32 slots, copy their logical K prefix into the caller's FP32 slots. `q_rstd_out`, `k_rstd_out`, `beta_eff_out` are passed through at logical shape. |

The selected gate is already preactivated. For finite raw gate transforms,
zero Q/K/V/state dimensions can remain an invariant zero subspace even if
their transformed gate is nonzero. This route does not assume finite raw
activations or add a synchronized finite-value scan: raw ordinary and safe
gate, `A_log`, `dt_bias`, `exp2` (including its public `None` default),
beta-sigmoid modes, V-first state,
intermediate-state export, absent initial/final state, GVA, and other
unmeasured combinations delegate to the original public entry. This also
avoids introducing `0 * Inf` or `0 * NaN` through padded raw channels.
Unsupported inputs continue to receive the original validation error.

Dense BSND and nonempty packed TND use equal Q/K/V head counts. A logical
caller-provided `chunk_indices` list currently retains the native route.
No backward or GDN gate semantics change.

Each physical Prepare, FwdH and Finalize still creates one compute task.
Padding, copies, cropping and the BF16 K100 FP32 conversion create extra
tasks; full public-call timing includes all of them. The test scripts under
`tests/p32/` compare the native alias, selected public wrapper and fixed
fla-org Triton implementation with one input, both cache modes, all public
returned caches, optional training slots and interleaved ABBA event samples.

## A2 acceptance snapshot

On Ascend910B3 with CANN 9.3.0 and the fixed fla-org `c55dc553` reference,
the complete V2 call passed 108/108 cases: K/V=60/60 and 100/100, BF16/FP16/
FP32, save/recompute, H96/T8192, H64/T4096, H2/T131072, and dense/equal-four/
mixed nonempty packed. All original `o`/`ht` assertions at threshold 0.005
passed. The selected and native calls had identical public cache values,
shapes, dtypes and presence. A separate 24-case H3/T258 check passed explicit
`q_hat`, `k_hat`, `q_rstd`, `k_rstd` and `beta_eff` slots in both modes.

The full-call benchmark used three warmups and four rotated ABBA rounds,
yielding 16 device-event and 16 wall samples per route on the same device.
All 108 padded device-event medians beat native and Triton; all 108 wall
medians beat native. The narrowest device-event gain was K100 BF16 save
balanced packed at H96/T8192 (pad/native ratio 0.974). A separate 145-case
production-wrapper flag audit had 20 selected calls, 119 exactly equal native
fallbacks and six identical native rejections. K64/V32 passed all six dtype
and cache-mode cache-contract regressions.

For BF16 save dense, full-call device-event medians in milliseconds were:

| Logical K | H/T | Native | Padded | Triton |
| --- | --- | ---: | ---: | ---: |
| 60 | 96/8192 | 38.269 | 28.388 | 50.745 |
| 60 | 64/4096 | 13.418 | 10.053 | 17.723 |
| 60 | 2/131072 | 35.955 | 19.442 | 38.609 |
| 100 | 96/8192 | 51.993 | 50.164 | 64.609 |
| 100 | 64/4096 | 17.822 | 16.803 | 22.019 |
| 100 | 2/131072 | 38.175 | 26.603 | 52.881 |

This snapshot used the isolated four-operator production wheel on A2, fixed
fla-org `c55dc553` and an actual 196608-byte UB Triton implementation. The
raw ABBA samples and loaded library hashes are retained in the local
acceptance artifacts. K128 BF16 H3/T258 mixed packed has an existing
original-naive `o` ratio above 0.005: with the frozen native oracle input,
both the public dispatcher and native V2 alias report `0.005916` in save and
recompute. It is excluded from the passing matrix. A3/A5 and backward are
outside this A2 forward validation.
