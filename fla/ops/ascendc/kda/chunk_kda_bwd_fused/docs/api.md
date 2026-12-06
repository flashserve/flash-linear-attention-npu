# ChunkKdaBwdFused (draft)

`ChunkKdaBwdFused` packages the chunk32 AIC + dual-AIV fused backward kernel as an L0 operator. The V2 route uses it only for the following saved-cache case. The implementation is W-free: the public `w` positional slot is accepted for API compatibility but is ignored and may be `None`; the L0 operator has no W input and the device never reads W from GM.

- `chunkSize=32`, `disable_recompute=true`, `layout="BNSD"`, B=1, K=V=128;
- T is a multiple of 64; each logical MIX block owns one head;
- no varlen metadata; `q_rstd` and `k_rstd` are either both absent or both present as head-major FP32 tensors, and their presence enables q/k L2Norm backward;
- q/k/v, aqk/akk, saved caches, dO, rawG and raw beta are BF16; aqk/akk use the chunk32 final dimension 32;
- ordinary beta sigmoid backward is supported when `use_beta_sigmoid_in_kernel=true` and FP32 head-major `beta_eff=sigmoid(raw_beta)` is supplied; `allow_neg_eigval=true` remains unsupported;
- gk, a_log and dt_bias are FP32;
- the `qgOptional` input to the chunk32 fused route is **BF16 qgScaled**, produced by forward Prepare as `BF16(FP32(BF16(qg)) * scale)`; the backward no longer multiplies termQ by scale. The chunk64 route keeps the original unscaled-qg contract.
- `safeGate=true`, `useGateInKernel=true`, `useExp2=true`, `stateVFirst=false`, `-5 <= lowerBound < 0`. The fused tiling passes `lowerBound` as a runtime FP32 scalar to gate backward; values outside this range reject before launch.

Other chunk32 requests reject before launch. The existing chunk64 Prepare/Dhu/Finalize route is unchanged.

## V2 data flow

The fused kernel consumes the public saved caches directly and writes dq/dk/dv/db/dg/dA/dBias. It does not allocate dAqk, dvLocal, dqRaw, dh or dvScan workspaces. Saved kg uses an independent GM→L1 load for dvScan. P is produced by direct BF16 Fixpipe into ND/NZ UB without FP32/high-residual storage; all vector arithmetic and reductions remain FP32 after loading BF16 values. The termW path is `(beta×kE).T@P`, with single-BF16 P for dKgb/dAkk/termW.

The optimized route consumes dO/rawG and writes dg/db directly in public token-major layout. AIC dO uses a strided TLA GM layout; AIV rawG/dg use batched 32-byte-strided DMA and db uses the corresponding byte-strided store. Only the small beta input retains `SwapHeadToken`, because packing 2-byte token-major rows into contiguous UB would otherwise be rounded to 32-byte UB bursts and overwrite subsequent gate metadata. q/k/v and dA/dBias need no layout conversion. Because the kernel accumulates dA/dBias with GM atomic-add, public outputs are zero-initialized directly with `InplaceZerosLike`; optional-output-absent calls use materialized internal zero buffers instead. This avoids the earlier internal-to-public `aclnnInplaceCopy` operations and does not rely on ACL output allocation providing the standalone runner's `ZeroBuffer` semantics. The already validated device body is otherwise unchanged.

When rstd is present, the existing FP32 `dq_hat` and `dk_hat` values are finalized as `(dq_hat - q_hat * sum(dq_hat * q_hat)) * q_rstd` and `(dk_hat - k_hat * sum(dk_hat * k_hat)) * k_rstd`. The reduction result is explicitly broadcast before the vector multiply. This changes only dq/dk; dg/dv/db/dA/dBias retain their original formulas. In sigmoid mode the kernel reads FP32 `beta_eff` in the existing beta UB slot and applies `db_logits = db_eff * beta_eff * (1-beta_eff)`; all other paths continue to use `beta_eff` without an extra derivative factor. The two modes are independent and can be enabled together. No scheduling op, physical buffer address, SyncCV edge or GM workspace is added.

## Kernel integration

`op_kernel/chunk_kda_bwd_fused.cpp` compiles the proven AIC/AIV bodies with side-specific `Kernel`/`SyncCV` names and supplies a normal OPP entry and host tiling. The standalone scheduler and `rtDevBinaryRegister` runner are not required at build or runtime. For the fixed-size B=1 route, V2 exposes the saved state as the kernel's `[chunkNum,H,128,128]` view without moving data.

## Tests

The self-contained tests live under `tests/atk/chunk_kda_bwd_fused` and drive the public V2 API directly; they do not depend on the public forward contract or modify `examples/chunk_kda.py`.

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_kda_bwd_fused -scope=accuracy
python3 tests/atk/chunk_kda_bwd_fused/test_chunk32_fused.py --device 0
python3 tests/atk/chunk_kda_bwd_fused/test_l2_beta_accuracy.py --device 0
```

The ATK cases cover H4/T256 and H4/T8192 with all seven backward outputs and an independent CPU recurrence golden. The direct smoke script checks the default, L2-only, sigmoid-only and combined routes, rejection of unsupported configurations, and a chunk64 regression. `test_l2_beta_accuracy.py` checks six H1/T64 and H4/T256 cases against the same executor's FP64 golden and BF16 benchmark, using the ATK `5.0/1.5/1.5` thresholds for max/mean/RMS ratios.

## Validation on Ascend950PR / CANN 9.2.1

- `bash build.sh --soc=ascend950 --pkg --vendor_name=fla_npu --ops=chunk_kda_bwd -j16`: passed; the fused L0 implementation is linked through the backward dependency list.
- ATK H4/T256 and H4/T8192: `total=2, passed=2, accuracy=Pass`, `Report status: 0`.
- Direct V2 smoke, all listed rejection cases and chunk64 regression smoke: passed.
- Real H96/T8192 V2, 30 iterations per run after token-major optimization: run 1 median/p99 `5241.53/5662.93 us`; run 2 `5442.30/5791.59 us`. Directly zero-initializing public atomic outputs then measured `5410.09/5986.83 us` and `5234.80/5583.78 us` in two further runs.
- Profiling shows `ChunkKdaBwdFused` at `4691.54 us`, beta transpose at `27.12 us`, and median fused start-to-start time of `5282.63 us`; the earlier route was `4529.59 us` for the kernel and `6081.75 us` start-to-start. The four large host transposes (about `1.13 ms`) have been removed.
- The standalone cand054 baseline remains about `4513 us` median. The current V2 route is faster than the initial `5966.91-6002.71 us` integration by about `525-761 us`, but has not fully matched the standalone runner. The benchmark includes API/output allocation, beta conversion, zero initialization and synchronization.

## qgScaled update (2026-12-01)

- Only the chunk32 fused route consumes qgScaled; the public token-major body and all other layout optimizations are preserved. The subsequent W-free update below supersedes the earlier W-containing device body.
- Public OPP build: passed. Public V2 ATK H4/T256/T8192: `total=2, passed=2, accuracy=Pass`, `Report status: 0`, xlsx `atk_chunk32_saved_reports_accuracy_2026-12-01-01-58-07.xlsx`.
- chunk32 fused smoke and chunk64 regression smoke: passed.
## W-free single-P update (2026-12-02)

- The L0 input list drops W. V2 accepts `w=None` for chunk32 while retaining the public positional slot for compatibility; chunk64 and recompute keep their existing W contract.
- P uses direct BF16 Fixpipe into ND/NZ UB without FP32/high-residual storage. dKgb residual and dAkk paired reduction are removed; all vector arithmetic and reductions remain FP32.
- Saved kg has an independent GM→L1 load for dvScan. The token-major dO/rawG/dg/db addressing from the original public route is preserved.
- Public OPP build passed. Public V2 ATK H4/T256/T8192 passed `total=2, passed=2, accuracy=Pass`, `Report status: 0`, xlsx `atk_chunk32_saved_reports_accuracy_2026-12-02-13-48-46.xlsx`.
- chunk32 smoke and rejection cases plus chunk64 regression smoke passed with `w=None`.
- Public H96/T8192 benchmark, 30 iterations per run: median/p99 `4913.60/5044.94 us` and `4846.96/5047.67 us`. Standalone cand085 s1 measured `4391.334/4401.176 us` in the consistent device-profiled comparison, versus cand054 `4526.378/4529.714 us`.

## L2Norm and beta sigmoid update (2026-12-06)

- Six L2-only, sigmoid-only and combined H1/T64/H4/T256 cases pass the ATK `5.0/1.5/1.5` thresholds for every output. `test_l2_beta_accuracy.py --long` also passes combined H4/T8192 for every output. Public V2 smoke passes all four chunk32 modes and the chunk64 regression. The final default GM-off 19-case regression executes 19/19 and passes 18/19; only the pre-existing case13 dA failure remains, with ratio `1.9134400128441553 > 1.5`.
- The hot microtasks use template-specialized beta/L2 paths, so the default path does not execute or inline the new feature arithmetic. Non-L2 calls use the existing gk pointer as an unread metadata placeholder and allocate no rstd workspace.
- Public V2 H96/T8192, warmup 5 and 30 measured calls: default Host median/p99 `5308.845/6441.180 us`, L2 `5492.815/5885.330 us`, beta sigmoid `5247.085/6134.280 us`, combined `5462.825/6007.210 us`.
- Device msprof ranges over 10 launches: default `4755.793-4770.823 us`, L2 `4950.831-4966.335 us`, beta sigmoid `4729.671-4742.447 us`, combined `4918.045-4933.233 us`. All four modes also passed the H96/T8192 finite-output check.
