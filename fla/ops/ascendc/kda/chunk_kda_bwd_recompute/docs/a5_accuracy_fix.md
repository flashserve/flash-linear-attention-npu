# A5 recompute accuracy correction

A5 fast-path qg/kg products must evaluate the exponential in FP32. Narrowing
its input to FP16 and clamping it to [-11, 11] imposes an incorrect nonzero
floor on decaying gates. The fallback must also multiply accumulated gate by
1/ln(2) when gate fusion is disabled and use_exp2 is enabled. A_log broadcast
remains on the vector pipe ordered by MTE2_V, avoiding scalar GetValue without
MTE2_S ordering. The changes add no UB/L1/workspace allocation.

## Device evidence

The fix was tested on PR #1324 commit
c4ca968446089b4293248483eecd56a0eaa66a18 plus these A5 corrections, with the
existing 200-case recompute_gva suite retargeted to ascend950. The CPU reference,
input range and thresholds were unchanged: accuracy 200/200; determinism 20/20
(three loops); instrumented memcheck 20/20, no ERROR/WARNING.

2026-12-01 performance recheck: Ascend950PR_9579, 28 AIC, physical device 7,
CANN 9.2.0-beta.2. Each model had five independent rounds, 20 warmups and 100
measured invocations per round. Take the median target MIX_AIC Task Duration
from msprof op_summary per round, then the median of five round medians.

| Model | B/HK/HV/T | Mode | Median |
|---|---|---|---|
| M1 | 1/16/128/11264 | fixed | 2.555701 ms |
| M2 | 1/16/128/16384 | packed 16x1024 | 3.740184 ms |

Both use K=V=128, chunk=64, BF16 data/g/beta, FP32 A_log/bias,
gate/exp2/bias enabled and lower_bound=-5.

The PR is rebased onto current main and preserves main's newer BF16
round-to-even cache casts. The historical device results above are evidence
for the corrections, not a device-test claim for the rebased commit. A2/A3 builds and end-to-end CI remain pending.

On 2026-12-07 the reviewed source was rebuilt for A5 after removing the
unused FP16 exponential implementation and committing the regression suites.
The committed executor and 200-case accuracy / 20-case memory JSONs passed
200/200 accuracy, 20/20 determinism (three loops), and 20/20 instrumented
memcheck with no ERROR/WARNING. See the operator ATK README for coverage
and reproduction. This revalidation includes main's newer BF16 cache casts.

## A5 A_log cache bounds

For HV<=256, copy exactly HV FP32 values with DataCopyPad into the 256-element
UB cache. For larger HV, load the current head's scalar into one of two disjoint
32-byte cache lines, indexed by the existing ping-pong buffer. Head-copy MTE2
waits for the buffer's MTE3_MTE2 credit, and its MTE2_V event orders consumption
by the RegBase VF. Fallback uses cache line zero under its existing reuse chain.
No new UB allocation or global head limit is introduced.

## Regression suite

[PR #1591](https://github.com/flashserve/flash-linear-attention-npu/pull/1591)
provides the shared ATK executor, CPU reference and frozen cases. From a
temporary worktree at the A5 fix, merge the test assets before running ATK.

```bash
git fetch https://github.com/flashserve/flash-linear-attention-npu.git refs/pull/1591/head
git merge --no-edit FETCH_HEAD
```

The nine large-head and internal singleton cases retain the seeds and
thresholds from the 2026-12-12 A5 device run.

The 2026-12-12 A5 rebuild passed 209 accuracy cases, 29 determinism cases
with three loops, and 29 instrumented memcheck cases with zero errors
or warnings. Historical model medians were 2.558350 ms for fixed T=11264
and 3.706166 ms for packed T=16384. Each median used five rounds with
20 warmups and 100 timed samples per round. The [ATK README](../../../../../../tests/atk/chunk_kda_bwd_recompute/README.md)
provides reproduction commands.
