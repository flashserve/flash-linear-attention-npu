# ChunkKdaBwdFused

`ChunkKdaBwdFused` packages the chunk32 AIC + dual-AIV fused backward kernel as an L0 operator. The V2 route is intentionally restricted to the same normalization and activation contract as the forward fused route: **q/k L2Norm and ordinary beta sigmoid are both mandatory**.

## Supported contract

- Ascend 950, `chunkSize=32`, `disable_recompute=true`, K=V=128, 1 <= H <= 4096;
- dense BNSD/BSND or packed NTD/TND with cumulative sequence offsets and sequence-major chunk indices. Dense layouts also accept varlen metadata with B=1;
- normalized BF16 `q_hat/k_hat` plus paired head-major FP32 `q_rstd/k_rstd`;
- raw BF16 or FP32 beta logits plus head-major FP32 `beta_eff=sigmoid(raw_beta)`;
- `use_beta_sigmoid_in_kernel=true`, `allow_neg_eigval=false`;
- q/k/v, aqk/akk, saved h and dO are BF16; rawG is BF16 or FP32; gk/a_log/dt_bias are FP32;
- `safeGate=true`, `useGateInKernel=true`, `useExp2=true`, `stateVFirst=false`, `-5 <= lowerBound < 0`.

No-L2, no-sigmoid, L2-only and sigmoid-only chunk32 calls reject in Python/ACLNN before launch. The chunk64 three-stage route is unchanged and does not inherit these fused-only restrictions.

The public `w` positional slot is accepted for compatibility but ignored and may be `None`; the L0 operator has no W input and never reads W from GM. The chunk32 `qgOptional` input is BF16 qgScaled; chunk64 keeps the original unscaled-qg contract.

## Scheduling and storage

The kernel writes db in head-major order. Torch exposes the same storage as a strided [B,T,H] or [T,H] tensor. Callers requiring contiguous db can use `db.contiguous()`. ACLNN also accepts a contiguous token-major output and converts the layout when needed.

Each task processes one sequence and one head. The launch uses at most one MIX block per physical AIC. Blocks take tasks in strides of blockDim and synchronize Cube and both AIVs before reusing local storage. Empty ranges skip computation. Cube and two Vector cores overlap Prepare, Dhu and Finalize across pairs of chunks in reverse order. The recurrence keeps dH in FP32 in UB. Cube consumes BF16 snapshots. Saved forward h stays BF16. The W-free path computes `P=Akk.T@dvScan` and `termW=(beta·kE).T@P`.

The wrapper converts v and output gradients between public and head-major layouts. Normalized q/k, rstd and beta_eff are already head-major. Raw gates and dO use token-major layout. Packed sequences carry (first token, length, first saved chunk). Each sequence starts with its own zero dH and gate suffix.

| Tiling key | Input | Behavior |
| --- | --- | --- |
| 0 | BF16 raw G and beta, dense B=1, T divisible by 64 | Aligned pairs |
| 1 | Other BF16 pairs | Per-sequence boundaries |
| 2 | FP32 raw G or beta | FP32 gate path with per-sequence boundaries |

For mixed precision, the wrapper promotes raw G when needed and returns db and dg in their respective input dtypes. The kernel reads FP32 beta_eff in every path.

For a short last chunk the first AIV stages a padded tile in workspace, repeats the final valid gate prefix and synchronizes with Cube and the second AIV. Varlen and partial-chunk launches reserve 94,720 bytes per task plus runtime workspace. Only valid rows are stored. For an odd chunk count the inactive lane of the last pair contributes no stores or atomic updates.

See [L2Norm backward](l2norm_backward.md) for the row reduction. Public tests live in `tests/atk/chunk_kda_bwd_fused/`.
