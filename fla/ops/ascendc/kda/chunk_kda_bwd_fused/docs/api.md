# ChunkKdaBwdFused (draft)

`ChunkKdaBwdFused` packages the chunk32 AIC + dual-AIV fused backward kernel as an L0 operator. The V2 route uses it only for the following saved-cache case:

- `chunkSize=32`, `disable_recompute=true`, `layout="BNSD"`, B=1, K=V=128;
- T is a multiple of 64; each logical MIX block owns one head;
- no varlen metadata or q/k rstd;
- q/k/v, aqk/akk, saved caches, dO, rawG and beta are BF16; aqk/akk use the chunk32 final dimension 32;
- gk, a_log and dt_bias are FP32;
- `safeGate=true`, `useGateInKernel=true`, `useExp2=true`, `stateVFirst=false`, `lowerBound=-5`.

Other chunk32 requests reject before launch. The existing chunk64 Prepare/Dhu/Finalize route is unchanged.

## V2 data flow

The fused kernel consumes the public saved caches directly and writes dq/dk/dv/db/dg/dA/dBias. It does not allocate dAqk, dvLocal, dqRaw, dh or dvScan workspaces.

The current draft uses `SwapHeadToken` for dO/rawG inputs and dg/db outputs, and reuses V2's `betaHead`. q/k/v and dA/dBias need no layout conversion. Because the kernel accumulates dA/dBias with GM atomic-add, the V2 route materializes zero-initialized internal accumulation buffers before launch and copies them to the optional public outputs afterward; ACL output allocation alone does not provide the standalone runner's `ZeroBuffer` semantics. The already validated device body is otherwise unchanged; a future token-major addressing optimization can remove those extra operations.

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
- Real H96/T8192 V2, 30 iterations per run: run 1 median/p99 `6002.71/6845.36 us`; run 2 `5966.91/6136.08 us`.
- The standalone cand054 baseline is about `4513 us` median. The current V2 route therefore adds about `1.45-1.49 ms` median latency. The benchmark includes API/output allocation, host layout conversion, zero initialization and synchronization; it is not an isolated transpose-only measurement.
