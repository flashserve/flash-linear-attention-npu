# ChunkKdaBwdFused (draft)

`ChunkKdaBwdFused` packages the chunk32 AIC + dual-AIV fused backward kernel as an L0 operator. The V2 route uses it only for the following saved-cache case:

- `chunkSize=32`, `disable_recompute=true`, `layout="BNSD"`, B=1, K=V=128;
- T is a multiple of 64; each logical MIX block owns one head;
- no varlen metadata or q/k rstd;
- q/k/v, aqk/akk, saved caches, dO, rawG and beta are BF16; aqk/akk use the chunk32 final dimension 32;
- gk, a_log and dt_bias are FP32;
- the `qgOptional` input to the chunk32 fused route is **BF16 qgScaled**, produced by forward Prepare as `BF16(FP32(BF16(qg)) * scale)`; the backward no longer multiplies termQ by scale. The chunk64 route keeps the original unscaled-qg contract.
- `safeGate=true`, `useGateInKernel=true`, `useExp2=true`, `stateVFirst=false`, `lowerBound=-5`.

Other chunk32 requests reject before launch. The existing chunk64 Prepare/Dhu/Finalize route is unchanged.

## V2 data flow

The fused kernel consumes the public saved caches directly and writes dq/dk/dv/db/dg/dA/dBias. It does not allocate dAqk, dvLocal, dqRaw, dh or dvScan workspaces.

The optimized route consumes dO/rawG and writes dg/db directly in public token-major layout. AIC dO uses a strided TLA GM layout; AIV rawG/dg use batched 32-byte-strided DMA and db uses the corresponding byte-strided store. Only the small beta input retains `SwapHeadToken`, because packing 2-byte token-major rows into contiguous UB would otherwise be rounded to 32-byte UB bursts and overwrite subsequent gate metadata. q/k/v and dA/dBias need no layout conversion. Because the kernel accumulates dA/dBias with GM atomic-add, public outputs are zero-initialized directly with `InplaceZerosLike`; optional-output-absent calls use materialized internal zero buffers instead. This avoids the earlier internal-to-public `aclnnInplaceCopy` operations and does not rely on ACL output allocation providing the standalone runner's `ZeroBuffer` semantics. The already validated device body is otherwise unchanged.

## Kernel integration

`op_kernel/chunk_kda_bwd_fused.cpp` compiles the proven AIC/AIV bodies with side-specific `Kernel`/`SyncCV` names and supplies a normal OPP entry and host tiling. The standalone scheduler and `rtDevBinaryRegister` runner are not required at build or runtime. For the fixed-size B=1 route, V2 exposes the saved state as the kernel's `[chunkNum,H,128,128]` view without moving data.

## Tests

The test directory is self-contained and drives the public V2 API directly; it does not depend on the public forward contract or modify `examples/chunk_kda.py`.

```bash
bash fla/ops/ascendc/kda/chunk_kda_bwd_fused/tests/run_atk.sh
python3 fla/ops/ascendc/kda/chunk_kda_bwd_fused/tests/test_chunk32_fused.py --device 0
python3 fla/ops/ascendc/kda/chunk_kda_bwd_fused/tests/benchmark_chunk32_fused.py --device 0
```

The ATK cases cover H4/T256 and H4/T8192 with all seven backward outputs and an independent NumPy recurrence golden. The direct smoke script checks rejection of recompute, non-64-multiple T, non-BNSD, varlen, FP32 raw-G and rstd inputs, followed by a chunk64 regression. The benchmark reports real H96/T8192 median/p99 and includes host layout conversion and synchronization.

## Validation on Ascend950PR / CANN 9.2.1

- `bash build.sh --soc=ascend950 --pkg --vendor_name=fla_npu --ops=chunk_kda_bwd -j16`: passed; the fused L0 implementation is linked through the backward dependency list.
- ATK H4/T256 and H4/T8192: `total=2, passed=2, accuracy=Pass`, `Report status: 0`.
- Direct V2 smoke, all listed rejection cases and chunk64 regression smoke: passed.
- Real H96/T8192 V2, 30 iterations per run after token-major optimization: run 1 median/p99 `5241.53/5662.93 us`; run 2 `5442.30/5791.59 us`. Directly zero-initializing public atomic outputs then measured `5410.09/5986.83 us` and `5234.80/5583.78 us` in two further runs.
- Profiling shows `ChunkKdaBwdFused` at `4691.54 us`, beta transpose at `27.12 us`, and median fused start-to-start time of `5282.63 us`; the earlier route was `4529.59 us` for the kernel and `6081.75 us` start-to-start. The four large host transposes (about `1.13 ms`) have been removed.
- The standalone cand054 baseline remains about `4513 us` median. The current V2 route is faster than the initial `5966.91-6002.71 us` integration by about `525-761 us`, but has not fully matched the standalone runner. The benchmark includes API/output allocation, beta conversion, zero initialization and synchronization.

## qgScaled update (2026-12-01)

- Only the chunk32 fused route consumes qgScaled; the public token-major body and all other layout optimizations are preserved. No W-free or single-BF16 experiment is included.
- Public OPP build: passed. Public V2 ATK H4/T256/T8192: `total=2, passed=2, accuracy=Pass`, `Report status: 0`, xlsx `atk_chunk32_saved_reports_accuracy_2026-12-01-01-58-07.xlsx`.
- chunk32 fused smoke and chunk64 regression smoke: passed.
- Public H96/T8192, 30 iterations per run: median/p99 `5305.79/6359.86 us` and `5154.00/5514.53 us`, within the existing public-route variability. Standalone qgScaled measured `4507.60/4516.95 us` and `4508.18/4513.37 us`, versus cand054 `4519.34/5810.02 us` and `4517.24/4522.96 us` in the same runs.
