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
