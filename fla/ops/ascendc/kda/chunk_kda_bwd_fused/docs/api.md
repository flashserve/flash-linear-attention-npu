# ChunkKdaBwdFused

`ChunkKdaBwdFused` packages the chunk32 AIC + dual-AIV fused backward kernel as an L0 operator. The V2 route is intentionally restricted to the same normalization and activation contract as the forward fused route: **q/k L2Norm and ordinary beta sigmoid are both mandatory**.

## Supported contract

- `chunkSize=32`, `disable_recompute=true`, `layout="BNSD"`, B=1, K=V=128, T a multiple of 64;
- dense saved-cache input, no varlen metadata;
- normalized BF16 `q_hat/k_hat` plus paired head-major FP32 `q_rstd/k_rstd`;
- raw BF16 beta logits plus head-major FP32 `beta_eff=sigmoid(raw_beta)`;
- `use_beta_sigmoid_in_kernel=true`, `allow_neg_eigval=false`;
- q/k/v, aqk/akk, saved caches, dO and rawG are BF16; gk/a_log/dt_bias are FP32;
- `safeGate=true`, `useGateInKernel=true`, `useExp2=true`, `stateVFirst=false`, `-5 <= lowerBound < 0`.

No-L2, no-sigmoid, L2-only and sigmoid-only chunk32 calls reject in Python/ACLNN before launch. The chunk64 three-stage route is unchanged and does not inherit these fused-only restrictions.

The public `w` positional slot is accepted for compatibility but ignored and may be `None`; the L0 operator has no W input and never reads W from GM. The chunk32 `qgOptional` input is BF16 qgScaled; chunk64 keeps the original unscaled-qg contract.

## Current implementation

- chunk32 AIC + dual AIV, one MIX block per head, with Prepare/Dhu/Finalize overlap across two chunks.
- W-free P route: `P=Akk.T@dvScan`, `termW=(beta·kE).T@P`.
- BF16 high + residual P; FP32 dv/db P, dkY and dv0; BF16 state/h across chunks; FP32 Exp, elementwise work, reductions and GEMM accumulation.
- `KdaFixBands` ROW_MAJOR M-split dual-target Fixpipe and `prep_dv0` FP32 NZ M-split dual-target Fixpipe.
- Intermediate data remains in L1/L0/UB; no additional GM workspace, scheduler op, physical address change or manual SyncCV change.

L2Norm is always enabled for this operator:

```text
dq = (dq_hat - q_hat * sum(dq_hat * q_hat)) * q_rstd
dk = (dk_hat - k_hat * sum(dk_hat * k_hat)) * k_rstd
```

The reduction result is explicitly broadcast with `ReduceSum + Duplicate` before the full-row multiply. L2 changes only final dq/dk; dg/dv/db/dA/dBias retain their original formulas.

Beta sigmoid is also always enabled. The kernel reads FP32 `beta_eff` in the existing beta UB slot and applies:

```text
db_logits = db_eff * beta_eff * (1-beta_eff)
```

BKE/dv/dk/dg/dA/dBias use `beta_eff` without another derivative factor. There is no runtime `useL2Norm` or `useBetaSigmoid` switch in the fused kernel or its tiling data.

## Tests

```bash
python3 tests/atk/chunk_kda_bwd_fused/test_chunk32_fused.py --device 0
python3 tests/atk/chunk_kda_bwd_fused/test_l2_beta_accuracy.py --device 0
python3 tests/atk/chunk_kda_bwd_fused/test_l2_beta_accuracy.py --device 0 --long
```

- From-scratch OPP package and Stable launcher builds pass.
- Public V2 combined smoke passes; no-L2, no-sigmoid, L2-only and sigmoid-only calls reject as required; chunk64 regression passes.
- Combined H1/T64, H4/T256 and combined H4/T8192 pass every output at ATK `max_re_ratio<=5`, `avg_re_ratio<=1.5`, `rmse_ratio<=1.5`.
- `Process`, get/rls, SyncCV, physical addresses and scheduler input are unchanged.

## Performance in the mandatory combined scenario

The comparison uses MindSpeed's actual composition: chunk64 three-stage L2Norm plus independent sigmoid backward, versus chunk32 fused L2Norm plus in-kernel sigmoid derivative. Native chunk32/chunk64 public BF16 caches use the same seed, H=96 and T=8192. Host uses warmup 5 and 30 alternating calls; Device uses msprof and includes the independent sigmoid Mul/Sub/Cast work.

| Implementation | Host median | Host p99 | Device median |
| --- | ---: | ---: | ---: |
| chunk64 three-stage + independent sigmoid backward | 8194.295 us | 8950.530 us | 7471.184 us |
| chunk32 fused combined | **5535.365 us** | **6110.130 us** | **4894.667 us** |
| Speedup (three-stage composition / fused) | **1.480x** | **1.465x** | **1.526x** |

These measurements cover only the mandatory L2Norm + beta sigmoid contract. They do not claim support or performance for no-L2, no-sigmoid, L2-only or sigmoid-only chunk32 calls.
